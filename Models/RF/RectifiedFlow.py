# Models/RectifiedFlow/RectifiedFlow.py
"""
RectifiedFlow 条件生成基线（官方建模移植：github.com/gnobitab/RectifiedFlow, ICLR 2023）。
仅采纳官方【建模】部分：z0 = 噪声先验，直桥 z_t = (1-t) z0 + t y，速度目标 v* = y - z0，
eps 时间调度；训练循环 / 采样器走本项目统一框架（与 BDF/RegGen 同一骨架，公平对比）。
条件注入 = 拼接（toy: Gen 第三段输入 x；真实数据: Unet3D 通道拼接），
即 conditional flow matching 的标准做法。

与 BDF 的本质区别：BDF 从源点 x 出发（x-桥，确定性翻译）；
RF 从噪声出发、x 全程作条件（噪声桥，生成式 p(y|x)）。
故 RF 的 nfe_1~8 差、需 50-100 步收敛是其方法本貌，不是实现问题。

接口对齐 BDF/RegGen：forward(cond, target) -> (loss, loss_dict)；
                    sample(cond, sample_steps, return_traj) -> (samples, nfe) 或 (samples, nfe, traj)。
注：t 以原始 [0,1] 送入网络（官方代码的 t*999 属于其 Unet 时间嵌入约定，Gen 裸拼接不适用）。
"""
from typing import Optional, Tuple, Dict, List, Union
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class NoiseSampler:
    """初始噪声先验（官方 init_type / init_noise_scale 语义）"""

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


class RectifiedFlow(nn.Module):
    def __init__(self, model: nn.Module,          # Generator（外置构造传入）
                 num_sample_steps: int = 50,      # 默认采样步数（官方工作区 50-100）
                 T: float = 1.0,
                 eps: float = 1e-3,               # 时间调度下截断（官方语义，数值稳定）
                 noise_scale: float = 1.0,        # 官方 init_noise_scale
                 init_type: str = 'gaussian',     # 官方 init_type
                 clip_range: Optional[Tuple[float, float]] = None,  # toy 点无界 -> None；真实数据 (-1, 1)
                 sigma_variance: float = 0.0):   # 官方 sigma_var；>0 转 SDE 采样，基线默认 0（纯 ODE）
        super().__init__()
        self.model = model
        self.num_sample_steps = num_sample_steps
        self.T = T
        self.eps = eps
        self.noise_sampler = NoiseSampler(noise_scale=noise_scale, init_type=init_type)
        self.clip_range = clip_range
        self.sigma_variance = sigma_variance

    def _model_forward(self, z: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.model(z, t, cond)

    # ================= 训练 step（官方建模：噪声起点 + 直桥 + 速度回归） =================
    def forward(self, cond: torch.Tensor, target: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, dev = cond.size(0), cond.device
        z0 = self.noise_sampler(target.shape, dev)              # 起点 = 噪声（非源点）
        t = torch.rand(B, 1, device=dev) * (self.T - self.eps) + self.eps
        z = (1 - t) * z0 + t * target
        v_pred = self._model_forward(z, t, cond)
        loss = F.mse_loss(v_pred, target - z0)                  # v* = y - z0
        return loss, {'mse': loss.item(), 'total': loss.item()}

    # ================= 单步推进（均匀 Euler，官方语义；sigma_variance>0 时转 SDE） =================
    def flow_step(self, z: torch.Tensor, k: int, n: int, x: torch.Tensor) -> torch.Tensor:
        num_t = k / n * (self.T - self.eps) + self.eps
        t = torch.full((z.size(0), 1), num_t, device=z.device)
        dt = 1.0 / n
        if self.sigma_variance > 0.0:
            sigma_t = (1.0 - num_t) * self.sigma_variance
            pred = self._model_forward(z, t, x)
            pred = pred + (sigma_t ** 2) / (2 * (self.noise_sampler.noise_scale ** 2) * ((1.0 - num_t) ** 2)) * \
                   (0.5 * num_t * (1.0 - num_t) * pred - 0.5 * (2.0 - num_t) * z)
            return z + pred * dt + sigma_t * math.sqrt(dt) * torch.randn_like(pred)
        return z + self._model_forward(z, t, x) * dt

    # ================= 采样（条件生成：从噪声出发，cond 全程注入） =================
    @torch.no_grad()
    def sample(self, cond: torch.Tensor, sample_steps: Optional[int] = None,
               return_traj: bool = False
               ) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, List[torch.Tensor]]]:
        n = sample_steps or self.num_sample_steps
        z = self.noise_sampler(cond.shape, cond.device)         # 起点 = 噪声；cond 仅作条件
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