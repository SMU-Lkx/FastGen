# Models/MeanFlows/MeanFlows.py
"""
MeanFlows 条件生成基线（Geng et al., ICLR 2025; 官方 PyTorch 实现 Gsunshine/py-meanflow）
配对直桥条件版。官方【建模】部分：平均速度场 u_theta(z, t, r, x)，r = 剩余时间；
恒等式（目标端 stopgrad，官方 bootstrap）：
    u(z_t,t,r) = (1-λ)·u(z_{t+λr}, t+λr, (1-λ)r) + λ·u(z_t, t, λr),   λ~U(0,1)
采样（官方 schedule）：z_{t+r'} = z_t + r'·u(z_t, t, r', x)，r' = (1-t)/(n-k)。

与官方从零训练配置的两处对应关系（均已注记，供 review 对照仓库）：
  1. 官方从零训练需锚定 u（论文中以预训练教师流蒸馏 u(·,·,0)≈v）；
     配对直桥上条件速度解析可得 v* = y - z0，故 velocity 损失直接以解析 v* 监督
     （等价于教师的条件流匹配锚，无教师偏差的合法替代）。
  2. 官方网络以傅里叶嵌入注入 (t, r)；Gen 为裸拼接 MLP，故将 (t,r) 打包进 t 槽位
     （self.model(z, cat([t,r]), x) -> 拼接 [z,t,r,x]，in_dim=6），Generator.py 无需改动。

与 BDF 的关系：u(z,t,1-t) = D(z,t,x)/(1-t)，即 BDF 的 G —— 本基线是 BDF 最直接的
同族对照（函数族相同，差别只在训练目标）。

接口对齐：forward(cond, target) -> (loss, loss_dict)；
          sample(cond, sample_steps, return_traj) -> (samples, nfe) 或 (samples, nfe, traj)。
"""
from typing import Optional, Tuple, Dict, List, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class NoiseSampler:
    """初始噪声先验（与 RF 基线同口径）"""

    def __init__(self, noise_scale: float = 1.0, init_type: str = 'gaussian'):
        self.noise_scale = noise_scale
        self.init_type = init_type

    def __call__(self, shape, device) -> torch.Tensor:
        if self.init_type == 'gaussian':
            return torch.randn(shape, device=device) * self.noise_scale
        if self.init_type == 'uniform':
            return (torch.rand(shape, device=device) * 2 - 1) * self.noise_scale
        if self.init_type == 'sphere':
            z = torch.randn(shape, device=device)
            z = z / (z.norm(dim=tuple(range(1, z.ndim)), keepdim=True) + 1e-12)
            return z * self.noise_scale
        raise ValueError(f"Unknown init_type: {self.init_type}")


class MeanFlows(nn.Module):
    def __init__(self, model: nn.Module,          # Generator（外置构造传入；in_dim=6，t 槽位装 (t,r)）
                 num_sample_steps: int = 20,      # 默认采样步数
                 T: float = 1.0,
                 eps: float = 1e-3,
                 noise_scale: float = 1.0,
                 init_type: str = 'gaussian',
                 clip_range: Optional[Tuple[float, float]] = None,
                 id_weight: float = 1.0,        # 恒等式损失权重（官方 bootstrap）
                 vel_weight: float = 1.0):      # 速度锚（官方教师蒸馏项的解析替代）
        super().__init__()
        self.model = model
        self.num_sample_steps = num_sample_steps
        self.T = T
        self.eps = eps
        self.noise_sampler = NoiseSampler(noise_scale=noise_scale, init_type=init_type)
        self.clip_range = clip_range
        self.id_weight = id_weight
        self.vel_weight = vel_weight

    def _u(self, z: torch.Tensor, t: torch.Tensor, r: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """官方 (t, r) 双条件注入的 Gen 等价：(t,r) 打包进 t 槽位 -> 拼接 [z, t, r, x]"""
        return self.model(z, torch.cat([t, r], dim=-1), cond)

    # ================= 训练 step（官方恒等式 + 解析速度锚） =================
    def forward(self, cond: torch.Tensor, target: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, dev = cond.size(0), cond.device
        z0 = self.noise_sampler(target.shape, dev)              # 起点 = 噪声
        t = torch.rand(B, 1, device=dev) * (self.T - self.eps) + self.eps
        r = torch.rand(B, 1, device=dev) * (self.T - t)          # r ~ U(0, 1-t)（官方）
        lam = torch.rand(B, 1, device=dev)                       # λ ~ U(0,1)
        v = target - z0                                          # 解析桥速度（常数场）
        z_t = (1 - t) * z0 + t * target

        t2, r2 = t + lam * r, (1 - lam) * r                      # 恒等式目标端
        z_t2 = z_t + (lam * r) * v
        u1 = self._u(z_t2, t2, r2, cond)
        u2 = self._u(z_t, t, lam * r, cond)
        u_pred = self._u(z_t, t, r, cond)
        ident = F.mse_loss(u_pred, ((1 - lam) * u1 + lam * u2).detach())
        vel = F.mse_loss(u_pred, v)
        loss = self.id_weight * ident + self.vel_weight * vel
        return loss, {'identity': ident.item(), 'velocity': vel.item(), 'total': loss.item()}

    # ================= 单步推进（r' = (1-t)/(n-k)，官方 schedule） =================
    def flow_step(self, z: torch.Tensor, k: int, n: int, x: torch.Tensor) -> torch.Tensor:
        t = k / n * (self.T - self.eps) + self.eps
        r = (self.T - t) / (n - k)
        tt = torch.full((z.size(0), 1), t, device=z.device)
        rr = torch.full((z.size(0), 1), r, device=z.device)
        return z + r * self._u(z, tt, rr, x)

    # ================= 采样（条件生成：从噪声出发） =================
    @torch.no_grad()
    def sample(self, cond: torch.Tensor, sample_steps: Optional[int] = None,
               return_traj: bool = False
               ) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, List[torch.Tensor]]]:
        n = sample_steps or self.num_sample_steps
        z = self.noise_sampler(cond.shape, cond.device)
        traj = [z.clone()] if return_traj else None
        for k in range(n):
            z = self.flow_step(z, k, n, cond)
            if return_traj:
                traj.append(z.clone())
        if self.clip_range is not None:
            z = torch.clamp(z, *self.clip_range)
        if return_traj:
            return z, n, traj
        return z, n