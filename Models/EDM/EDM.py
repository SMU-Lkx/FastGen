"""
EDM (Karras et al., NeurIPS 2022) —— 条件配对版, 忠实官方 NVlabs/edm 实现

对应关系(均已与官方代码逐行核对, training/loss.py + generate.py):
- 预条件化 (Eq.7 / networks.py EDMPrecond):
    D(x;σ) = c_skip·x + c_out·F(c_in·x, c_noise, cond)
    c_skip = σd²/(σ²+σd²), c_out = σ·σd/√(σ²+σd²), c_in = 1/√(σ²+σd²)
    c_noise = lnσ/4   <-- 注意与 CM 的 250·lnσ 不同, 各自忠实官方
- 训练 (Sec.5 / loss.py EDMLoss): lnσ ~ N(P_mean=-1.2, P_std=1.2), 连续采样
    loss = λ(σ)·‖D−y‖², λ(σ) = (σ²+σd²)/(σ·σd)²
    官方按像素 sum 归约, 我们按逐样本像素 mean (差常数因子 D, 不影响训练)
- 采样 (Algorithm 2 / generate.py edm_sampler): Karras ρ=7 网格 (σ_max→σ_min, 末位补 0)
    churn γ=min(S_churn/N, √2−1) 仅当 σ∈[S_tmin,S_tmax]; x_hat=x+√(t_hat²−t²)·S_noise·ε
    Euler 步 + 非末步 Heun 二阶校正; Heun N 步 NFE=2N−1, Euler N 步 NFE=N
    另支持 solver='euler' (官方 ablation_sampler 同款)
- [增广] 传入 augment_pipe (util.augment.AugmentPipe 配对移植版) 时, 训练前对 (cond, target)
    做配对增广(几何共享参数/像素只动 target), 条件向量随网络输入注入(防增广泄漏);
    采样时网络见到全零向量(=恒等增广=训练分布中的无增广状态)。评估/采样不需要 pipe。

配置口径: edm_config 所有键必填, 缺失即 KeyError(拒绝静默默认, 未配置必须显式写出)。
框架约定偏离 (论文方法节需备案):
1. EMA: 官方 halflife 0.5 Mimg 动态衰减; 我们用框架统一 ema_pytorch β=0.95
2. 优化器: 官方 Adam lr=1e-3 β₂=0.999 bs=512; 我们用框架 lr=1e-4 β₂=0.99 bs=8
3. 增广: [增广] 官方 non-leaky AugmentPipe + 条件向量 (augment_pipe 非 None 时启用);
    未启用时无增广
4. 采样输出 clamp(-1,1): 官方采样器不 clamp (存图时才截断); 为与 CM/BDF 评估口径一致
5. 全程 fp32: 官方采样网格/状态用 float64, 我们仅网格用 float64 计算后转 fp32

接口约定(与 train_Drift.py / image_plots.py 对齐, 同 CM.py):
- forward(cond, target) -> (loss, loss_dict)   # loss_dict 含 'total' 供 val 循环消费
- sample(cond, sample_steps=k) -> (pred, nfe)  # nfe 为实际网络求值次数 (heun: 2k-1, euler: k)
- sample(cond, sample_steps=k, return_traj=True) -> (pred, nfe, traj)  # traj: (B, k+1, C, H, W)
- num_sample_steps 属性: 可视化 run_img2d_vis 经 getattr 读取
"""
import math
import torch
import torch.nn as nn
from util.augment import AugmentMixin


class EDM(AugmentMixin, nn.Module):
    def __init__(self, net, num_sample_steps=18, edm_config=None, augment_pipe=None):
        super().__init__()
        self.net = net
        self.num_sample_steps = num_sample_steps
        # [增广] 官方 AugmentPipe 配对移植版；None=不启用（评估旧权重/旧配置时）
        self.augment_pipe = augment_pipe
        if augment_pipe is not None:
            assert getattr(net, 'aug_dim', 0) == augment_pipe.label_dim, \
                f'net.aug_dim={getattr(net, "aug_dim", 0)} 与 augment_pipe.label_dim={augment_pipe.label_dim} 不一致'

        # 配置全部必填：缺失键直接 KeyError，拒绝静默默认（未配置=显式报错）
        if edm_config is None:
            edm_config = {}
        if not isinstance(edm_config, dict):        # load_config 返回属性命名空间
            edm_config = vars(edm_config)
        self.sigma_data = float(edm_config['sigma_data'])
        self.sigma_min = float(edm_config['sigma_min'])
        self.sigma_max = float(edm_config['sigma_max'])
        self.rho = float(edm_config['rho'])
        self.P_mean = float(edm_config['P_mean'])
        self.P_std = float(edm_config['P_std'])
        # 采样器 (Algorithm 2): S_churn=0 为确定性; churn 值需按数据调 (论文 Appendix E.2)
        self.S_churn = float(edm_config['S_churn'])
        self.S_tmin = float(edm_config['S_tmin'])
        self.S_tmax = float(edm_config['S_tmax'])
        self.S_noise = float(edm_config['S_noise'])
        self.solver = str(edm_config['solver'])
        assert self.solver in ('heun', 'euler'), "solver 仅支持 'heun' / 'euler'"

    # ---------- 官方公式 ----------
    def _scalings(self, sigma, ndim):
        # EDMPrecond (networks.py): 无 (σ−σmin) 平移, 与 CM 边界条件变体略有差异, 各自忠实官方
        shape = (-1,) + (1,) * (ndim - 1)
        s2 = (sigma ** 2).view(shape)
        sd2 = self.sigma_data ** 2
        c_skip = sd2 / (s2 + sd2)
        c_out = sigma.view(shape) * self.sigma_data / torch.sqrt(s2 + sd2)
        c_in = 1.0 / torch.sqrt(s2 + sd2)
        return c_skip, c_out, c_in

    def _f(self, x, sigma, cond, aug_vec=None):
        # 官方 D(x;σ) = c_skip·x + c_out·F(c_in·x, lnσ/4, cond); sigma 支持标量或 (B,)
        if not torch.is_tensor(sigma):
            sigma = torch.full((x.shape[0],), float(sigma), device=x.device)
        c_skip, c_out, c_in = self._scalings(sigma, x.ndim)
        t_embed = (torch.log(sigma) / 4.0).view(-1, 1)     # 官方 c_noise = lnσ/4
        if aug_vec is None:
            return c_skip * x + c_out * self.net(c_in * x, t_embed, cond)
        return c_skip * x + c_out * self.net(c_in * x, t_embed, cond, aug=aug_vec)  # [增广]

    def _karras_grid(self, n, device):
        # 官方 edm_sampler: float64 计算, grid[0]=σ_max ... grid[-1]=σ_min
        ir = 1.0 / self.rho
        steps = torch.arange(n, dtype=torch.float64, device=device)
        return (self.sigma_max ** ir + steps / (n - 1) *
                (self.sigma_min ** ir - self.sigma_max ** ir)) ** self.rho

    # ---------- 训练 ----------
    def forward(self, cond, target):
        # [增广] 官方训练流程: 干净图先增广再加噪; 条件向量随网络输入注入(全 0 = 无增广)。
        # self.training=False（val/eval）时 maybe_augment 恒等返回 -> val 损失在干净数据上计算
        cond, target, aug_vec = self.maybe_augment(cond, target)  # 配对增广: 几何共享参数, 像素只动 target

        # 官方 EDMLoss: lnσ ~ N(P_mean, P_std); loss = λ(σ)·‖D−y‖²
        b = target.shape[0]
        device = target.device
        sigma = (self.P_mean + self.P_std * torch.randn(b, device=device)).exp()
        eps = torch.randn_like(target)
        view = (b,) + (1,) * (target.ndim - 1)
        z = target + sigma.view(view) * eps
        denoised = self._f(z, sigma, cond, aug_vec)
        loss_per_sample = ((denoised - target) ** 2).view(b, -1).mean(dim=1)  # 官方 sum, 差常数因子 D
        lam = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        loss = (lam * loss_per_sample).mean()
        return loss, {'total': loss.item(), 'sigma_mean': float(sigma.mean())}

    # ---------- 采样 ----------
    @torch.no_grad()
    def sample(self, cond, sample_steps=None, return_traj=False):
        steps = self.num_sample_steps if sample_steps is None else int(sample_steps)
        b = cond.shape[0]
        device = cond.device
        shape = (b,) + tuple(cond.shape[1:])
        if steps <= 1:
            # 1-NFE: 单次去噪 σ_max·ε -> D(·;σ_max)
            z = torch.randn(shape, device=device) * self.sigma_max
            sigma = torch.full((b,), self.sigma_max, device=device)
            x0 = self._f(z, sigma, cond).clamp(-1, 1)
            if return_traj:
                return x0, 1, torch.stack([z, x0], dim=1)
            return x0, 1
        # 官方 edm_sampler (Algorithm 2)
        t_steps = torch.cat([self._karras_grid(steps, device),
                             torch.zeros(1, dtype=torch.float64, device=device)])  # 末位 0
        x = t_steps[0].float() * torch.randn(shape, device=device)
        pts = [x.clone()]
        nfe = 0
        for i in range(steps):
            t_cur, t_next = float(t_steps[i]), float(t_steps[i + 1])
            # churn: 临时升噪 (仅当 σ∈[S_tmin, S_tmax])
            gamma = min(self.S_churn / steps, math.sqrt(2) - 1) \
                if self.S_tmin <= t_cur <= self.S_tmax else 0.0
            t_hat = t_cur + gamma * t_cur
            if gamma > 0:
                eps = torch.randn(shape, device=device)
                x = x + math.sqrt(max(t_hat ** 2 - t_cur ** 2, 0.0)) * self.S_noise * eps
            # Euler 步
            denoised = self._f(x, t_hat, cond)
            d = (x - denoised) / t_hat
            x_next = x + (t_next - t_hat) * d
            nfe += 1
            # Heun 二阶校正 (末步跳过, 与官方 if i < num_steps-1 一致)
            if self.solver == 'heun' and i < steps - 1:
                denoised2 = self._f(x_next, t_next, cond)
                d_prime = (x_next - denoised2) / t_next
                x_next = x + (t_next - t_hat) * 0.5 * (d + d_prime)
                nfe += 1
            x = x_next
            pts.append(x.clone())
        out = x.clamp(-1, 1)
        if return_traj:
            return out, nfe, torch.stack(pts, dim=1)
        return out, nfe


if __name__ == '__main__':
    class _MockUnet2D(nn.Module):
        def __init__(self, aug_dim=0):
            super().__init__()
            self.aug_dim = aug_dim
            self.conv = nn.Conv2d(6, 3, 3, padding=1)
            self.aug_mlp = nn.Linear(aug_dim, 16) if aug_dim > 0 else None

        def forward(self, z, t, x, aug=None):
            assert t.shape == (z.shape[0], 1)
            assert (aug is None) == (self.aug_dim == 0)
            return self.conv(torch.cat([z, x], dim=1))

    # 完整官方默认配置（必填全键；与 config/EDM/*.yaml 的 edm_config 块一致）
    FULL_CFG = dict(sigma_data=0.5, sigma_min=0.002, sigma_max=80.0, rho=7.0,
                    P_mean=-1.2, P_std=1.2, solver='heun',
                    S_churn=0.0, S_tmin=0.05, S_tmax=50.0, S_noise=1.003)

    torch.manual_seed(0)
    m = EDM(_MockUnet2D(), num_sample_steps=4, edm_config=dict(FULL_CFG))
    c = torch.randn(4, 3, 16, 16)
    y = torch.randn(4, 3, 16, 16)
    loss, ld = m(c, y)
    loss.backward()
    f1, nfe1 = m.sample(c, sample_steps=1)
    fN, nfeN, traj = m.sample(c, sample_steps=4, return_traj=True)
    fE, nfeE = m.sample(c, sample_steps=4)   # heun: 4 步 -> 7 NFE
    m_euler = EDM(_MockUnet2D(), edm_config=dict(FULL_CFG, solver='euler'))
    fEu, nfeEu = m_euler.sample(c, sample_steps=4)  # euler: 4 NFE
    m_churn = EDM(_MockUnet2D(), edm_config=dict(FULL_CFG, S_churn=80.0))
    fC, nfeC = m_churn.sample(c, sample_steps=4)    # churn 分支
    # [增广] 配对增广路径（label_dim=1 的极简 pipe）
    class _MockPipe(nn.Module):
        label_dim = 1
        def forward(self, cond, img):
            return cond.flip(3), img.flip(3), torch.zeros(cond.shape[0], 1)
    m_aug = EDM(_MockUnet2D(aug_dim=1), edm_config=dict(FULL_CFG), augment_pipe=_MockPipe())
    loss_aug, ld_aug = m_aug(c, y)
    # 缺配置必报错（KeyError）
    try:
        EDM(_MockUnet2D(), edm_config=dict(solver='heun'))
        print('缺配置未报错 -- FAIL')
    except KeyError as e:
        print(f'缺配置 KeyError ok: {e}')
    # 边界: σ=σ_min 时 c_skip→1, c_out→0, D(x;σ_min)≈x
    s_min = torch.full((4,), 0.002)
    x_t = torch.randn(4, 3, 16, 16)
    with torch.no_grad():
        m.eval()
        d_min = m._f(x_t, s_min, c)
    print(f'loss={ld["total"]:.4f} sigma_mean={ld["sigma_mean"]:.3f} | '
          f'1-step={tuple(f1.shape)} nfe={nfe1} | 4-step={tuple(fN.shape)} nfe={nfeN} '
          f'(euler={nfeEu}, churn={nfeC}) traj={tuple(traj.shape)} | '
          f'aug-loss={ld_aug["total"]:.4f} | '
          f'D(x;σ_min)≈x? max|D−x|={float((d_min - x_t).abs().max()):.2e}')