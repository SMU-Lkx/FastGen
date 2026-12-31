"""
Consistency Model (Song et al., 2023) —— 条件配对版, 忠实官方 openai/consistency_models 实现

对应关系(均已与官方代码逐行核对):
- Karras 预条件化: denoised = c_skip*z + c_out*F(c_in*z, 250*ln sigma, cond)
  c_in/c_skip/c_out 同官方 get_scalings_for_boundary_condition, sigma_data=0.5
- CT 损失: 同一 eps 的相邻网格点对, loss(f_theta(噪点), sg[f_ema(净点)]), lambda=1 (uniform)
  与官方 consistency_losses 中 teacher_model=None 分支一致
  (官方用真值 x0 做一步 Euler 推出第二点, 代数上严格等于 x + t2*eps, 即同噪声共线)
  loss_norm='lpips' 时为官方原版 LPIPS 损失 (karras_diffusion.consistency_losses 的 lpips 分支)；
  loss_norm='l2' 为我们首跑的对照版 —— 注意: 近确定性数据上 L2 存在退化解
  (f(x,σ)=条件均值, 与输入噪声无关, loss≡0), facades 首跑已实证塌缩, 勿用作主结果
- 网格: Karras rho=7, [sigma_min, sigma_max], N(k) 渐进 (论文 Appendix C 公式)
- 教师: 深拷贝 + EMA, mu(k) = exp(s0*ln(mu0)/N(k)), 每个 optimizer step 更新一次
  (对应官方 CMTrainLoop._update_target_ema; mu 做了 <= ema_cap 的 clip, 防官方初期 >1 的怪癖)
- 采样: 单步 = f(sigma_max*eps, sigma_max), 同官方 sample_onestep
  多步 = 官方 stochastic_iterative_sampler: x0 = f(x, sigma_i) 后重注新鲜噪声
  sqrt(sigma'^2 - sigma_min^2), 与 BDF 的同一噪声跳转不同, 勿混

接口约定(与 train_Drift.py / image_plots.py 对齐):
- forward(cond, target) -> (loss, loss_dict)   # loss_dict 含 'total' 供 val 循环消费
- sample(cond, sample_steps=k) -> (pred, nfe)  # nfe 占位(基线同口径, 恒 None)
- sample(cond, sample_steps=k, return_traj=True) -> (pred, nfe, traj)  # traj: (B, k+1, C, H, W)
- num_sample_steps 属性: 可视化 run_img2d_vis 经 getattr 读取
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CM(nn.Module):
    def __init__(self, net, num_sample_steps=4, cm_config=None):
        super().__init__()
        self.net = net
        self.num_sample_steps = num_sample_steps

        self.teacher = copy.deepcopy(net)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        if cm_config is None:
            cm_config = {}
        if not isinstance(cm_config, dict):        # load_config 返回属性命名空间
            cm_config = vars(cm_config)
        self.sigma_data = float(cm_config.get('sigma_data', 0.5))
        self.sigma_min = float(cm_config.get('sigma_min', 0.002))
        self.sigma_max = float(cm_config.get('sigma_max', 80.0))
        self.rho = float(cm_config.get('rho', 7.0))
        self.start_scales = int(cm_config.get('start_scales', 2))
        self.end_scales = int(cm_config.get('end_scales', 200))
        self.total_steps = int(cm_config.get('total_steps', 15000))
        self.start_ema = float(cm_config.get('start_ema', 0.95))
        self.ema_cap = float(cm_config.get('ema_cap', 0.9999))
        # 损失: 官方 CT 原版为 lpips; l2 为对照版(近确定性数据上存在退化解, 见 docstring)
        self.loss_norm = str(cm_config.get('loss_norm', 'l2'))
        assert self.loss_norm in ('l2', 'lpips')
        self.lpips_net = str(cm_config.get('lpips_net', 'vgg'))   # lpips backbone: vgg | alex
        self.l2_weight = float(cm_config.get('l2_weight', 0.0))   # lpips 下叠加 L2 权重 (0=纯官方)
        object.__setattr__(self, '_lpips', None)   # 懒加载, 防 nn.Module 注册 (不进 EMA/ckpt)
        self.register_buffer('train_step', torch.zeros((), dtype=torch.long))

    # ---------- 官方公式 ----------
    def _scalings(self, sigma, ndim):
        shape = (-1,) + (1,) * (ndim - 1)
        d = (sigma - self.sigma_min).view(shape)
        s2 = (sigma ** 2).view(shape)
        sd2 = self.sigma_data ** 2
        c_skip = sd2 / (d ** 2 + sd2)
        c_out = d * self.sigma_data / torch.sqrt(s2 + sd2)
        c_in = 1.0 / torch.sqrt(s2 + sd2)
        return c_skip, c_out, c_in

    def _f(self, net, z, sigma, cond):
        # sigma: (B,) 噪声尺度; 返回值 = 官方 denoise(...)[1]
        c_skip, c_out, c_in = self._scalings(sigma, z.ndim)
        t_embed = (250.0 * torch.log(sigma)).view(-1, 1)
        return c_skip * z + c_out * net(c_in * z, t_embed, cond)

    def _loss_fn(self, pred, target):
        # 官方 karras_diffusion.consistency_losses: loss_norm='lpips' 分支为
        # LPIPS(pred, target) 全图平均 (lpips 包输入 [-1,1], 与数据归一化一致);
        # backbone 做成配置项 (官方具体 net 以仓库为准, 待核对)
        if self.loss_norm == 'lpips':
            if self._lpips is None:
                try:
                    import lpips
                except ImportError as e:
                    raise ImportError("loss_norm='lpips' 需要: pip install lpips") from e
                object.__setattr__(self, '_lpips',
                                   lpips.LPIPS(net=self.lpips_net, verbose=False).to(target.device))
                for p in self._lpips.parameters():
                    p.requires_grad_(False)
            elif next(self._lpips.parameters()).device != target.device:
                self._lpips.to(target.device)
            loss = self._lpips(pred, target).mean()
            if self.l2_weight > 0:                  # 0 = 纯 LPIPS (官方); >0 为混合 (调试用)
                loss = loss + self.l2_weight * F.mse_loss(pred, target)
            return loss
        return F.mse_loss(pred, target)             # l2: 首跑对照版 (近确定性数据上可能塌缩)

    def _karras_grid(self, n, device):
        # 官方 get_sigmas_karras: grid[0]=sigma_max(最噪) ... grid[-1]=sigma_min
        ramp = torch.linspace(0, 1, n, device=device)
        ir = 1.0 / self.rho
        return (self.sigma_max ** ir + ramp * (self.sigma_min ** ir - self.sigma_max ** ir)) ** self.rho

    def _num_scales(self, step):
        # 论文 Appendix C: N(k) = ceil(sqrt(k/K*((s1+1)^2 - s0^2) + s0^2) - 1) + 1
        k = min(step, self.total_steps)
        s = math.sqrt((k / self.total_steps) * ((self.end_scales + 1) ** 2 - self.start_scales ** 2)
                      + self.start_scales ** 2) - 1
        return max(int(math.ceil(s)) + 1, 2)

    def _target_ema(self, n):
        # 论文 Appendix C: mu(k) = exp(s0 * ln(mu0) / N(k))
        return min(math.exp(self.start_scales * math.log(self.start_ema) / n), self.ema_cap)

    # ---------- 训练 ----------
    def forward(self, cond, target):
        b = target.shape[0]
        device = target.device
        n = self._num_scales(int(self.train_step))
        grid = self._karras_grid(n, device)
        idx = torch.randint(0, n - 1, (b,), device=device)
        t_n, t_c = grid[idx], grid[idx + 1]            # 噪点 / 净点(相邻网格)
        eps = torch.randn_like(target)
        view = (b,) + (1,) * (target.ndim - 1)
        z_n = target + eps * t_n.view(view)
        z_c = target + eps * t_c.view(view)
        f_student = self._f(self.net, z_n, t_n, cond)
        with torch.no_grad():
            f_target = self._f(self.teacher, z_c, t_c, cond)
        loss = self._loss_fn(f_student, f_target)      # lambda = 1, uniform
        return loss, {'total': loss.item(), 'n_scales': float(n)}

    @torch.no_grad()
    def update_teacher(self):
        # 对应官方 CMTrainLoop._update_target_ema, 每个 optimizer step 后调用一次
        mu = self._target_ema(self._num_scales(int(self.train_step)))
        for pt, ps in zip(self.teacher.parameters(), self.net.parameters()):
            pt.mul_(mu).add_(ps.detach(), alpha=1 - mu)
        self.train_step += 1

    # ---------- 采样 ----------
    @torch.no_grad()
    def sample(self, cond, sample_steps=None, return_traj=False):
        # sample_steps = NFE(网络评估次数); 1 步即官方 sample_onestep
        steps = self.num_sample_steps if sample_steps is None else int(sample_steps)
        b = cond.shape[0]
        device = cond.device
        shape = (b,) + tuple(cond.shape[1:])
        if steps <= 1:
            sigma = torch.full((b,), self.sigma_max, device=device)
            z = torch.randn(shape, device=device) * self.sigma_max
            x0 = self._f(self.net, z, sigma, cond).clamp(-1, 1)
            if return_traj:
                return x0, None, torch.stack([z, x0], dim=1)
            return x0, None
        # 多步: 官方 stochastic_iterative_sampler, ts 在 40 点网格均布(末点=sigma_min)
        n_grid = 40
        grid = self._karras_grid(n_grid, device)
        ts = torch.linspace(0, n_grid - 1, steps + 1).round().long()
        x = torch.randn(shape, device=device) * self.sigma_max
        pts = [x]
        for i in range(steps):
            sigma = grid[ts[i]].expand(b)
            x0 = self._f(self.net, x, sigma, cond).clamp(-1, 1)   # 官方 clip_denoised
            if i < steps - 1:
                sig_next = float(grid[ts[i + 1]])
                x = x0 + torch.randn_like(x0) * math.sqrt(sig_next ** 2 - self.sigma_min ** 2)
            else:
                x = x0
            pts.append(x)
        out = x.clamp(-1, 1)
        if return_traj:
            return out, None, torch.stack(pts, dim=1)
        return out, None


if __name__ == '__main__':
    class _MockUnet2D(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(6, 3, 3, padding=1)

        def forward(self, z, t, x):
            assert t.shape == (z.shape[0], 1)
            return self.conv(torch.cat([z, x], dim=1))

    torch.manual_seed(0)
    m = CM(_MockUnet2D(), num_sample_steps=4, cm_config=dict(total_steps=15000))
    c = torch.randn(4, 3, 16, 16)
    y = torch.randn(4, 3, 16, 16)
    loss, ld = m(c, y)
    loss.backward()
    m.update_teacher()
    f1, _ = m.sample(c, sample_steps=1)
    fN, _, traj = m.sample(c, sample_steps=4, return_traj=True)
    print(f'[l2] loss={ld["total"]:.4f} n_scales={ld["n_scales"]} | 1-step={tuple(f1.shape)} '
          f'4-step={tuple(fN.shape)} traj={tuple(traj.shape)}')
    # l2 模式下 _lpips 应保持未加载; state_dict 不应含 lpips 键
    assert m._lpips is None and not any('lpips' in k for k in m.state_dict().keys())
    try:
        m_lp = CM(_MockUnet2D(), cm_config=dict(loss_norm='lpips', lpips_net='alex'))
        loss_lp, ld_lp = m_lp(c, y)
        loss_lp.backward()
        print(f'[lpips] loss={ld_lp["total"]:.4f} n_scales={ld_lp["n_scales"]} '
          f'(lpips 键进 state_dict: {any("lpips" in k for k in m_lp.state_dict().keys())})')
    except ImportError:
        print('[lpips] 包未安装，跳过 lpips 分支自测（服务器需 pip install lpips）')