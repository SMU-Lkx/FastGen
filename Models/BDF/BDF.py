# Models/BDF/BDF.py
"""
Bridge Displacement Flow (BDF) 封装：训练 step + 采样。
接口对齐 RectifiedFlow：forward(cond, target) -> (loss, loss_dict)；
                       sample(cond, sample_steps, return_traj) -> (samples, nfe) 或 (samples, nfe, traj)。
  - sample_steps=1：单步直达（循环第 0 步 t=0、系数 1，数学上自动退化，无分支）
  - sample_steps=n：剩余比例步长积分（D 精确时 n 步恰好到达）
  - return_traj=True：额外返回录制轨迹 traj = [z_0, z_1, ..., z_n]（可视化纯数据消费）

[增广] 传入 augment_pipe (util.augment.AugmentPipe 配对移植版) 时，训练前对 (cond, target)
  做配对增广，条件向量随每一次网络调用注入（主监督 + boundary/consistency/smooth_reg
  内的全部调用，由 losses._model 统一出口）；Unet2D 的 aug_mlp 为 bias=False，故采样时
  不传向量（None）与训练分布中的零向量严格等价，sample 路径零改动。
  eval 时 maybe_augment 恒等返回（None）-> val 损失与采样口径一致。
"""
from typing import Optional, Tuple, Dict, Any, List, Union
import torch
import torch.nn as nn
from util.LossManager import LossManager, LossContext
from util.augment import AugmentMixin      # [增广] 框架级统一增广入口（训练期生效，eval 自动关闭）
from Models.BDF import losses as L


class BDF(AugmentMixin, nn.Module):
    def __init__(self,
                 model: nn.Module,                    # Generator（外置构造传入）
                 num_sample_steps: int = 20,          # 默认采样步数（sample_steps=None 时使用）
                 T: float = 1.0,
                 loss_config: Optional[Dict[str, Any]] = None,
                 bridge_config: Optional[Dict[str, Any]] = None,
                 augment_pipe=None):                  # [增广] AugmentPipe；None=不启用（toy/旧实验）
        super().__init__()
        self.model = model
        self.num_sample_steps = num_sample_steps
        self.T = T
        # [增广] 与 EDM 同款守卫：网络条件向量宽度必须等于 pipe 维度（build_utils 已推导，此为双保险）
        self.augment_pipe = augment_pipe
        if augment_pipe is not None:
            assert getattr(model, 'aug_dim', 0) == augment_pipe.label_dim, \
                f'net.aug_dim={getattr(model, "aug_dim", 0)} 与 augment_pipe.label_dim={augment_pipe.label_dim} 不一致'

        self.loss_config = loss_config or {'bridge': {'enabled': True, 'weight': 1.0}}
        self.bridge_config = bridge_config or {}
        self.add_noise = self.bridge_config.get('add_noise', False)
        self.noise_scale = self.bridge_config.get('noise_scale', 0.0)

        # ---- 集中式损失管理：全部实现一次注册，调度与记账交给 LossManager ----
        self.loss_manager = LossManager(self.loss_config)
        for name, fn in [('bridge', L.bridge_loss), ('boundary', L.boundary_loss),
                         ('consistency', L.consistency_loss),
                         ('smooth_reg', L.smooth_reg_loss), ('mmd', L.mmd_loss)]:
            self.loss_manager.register(name, fn)

    # ================= 训练 step =================
    def forward(self, cond: torch.Tensor, target: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, dev = cond.size(0), cond.device
        # [增广] 训练期配对增广（几何共享参数/像素只动 target）；eval 时恒等返回 aug_vec=None
        x, y, aug_vec = self.maybe_augment(cond, target)

        t = torch.rand(B, 1, device=dev)
        tw = t.view(B, *([1] * (x.ndim - 1)))   # 广播视图：图像 (B,1,1,1)，点 (B,1)
        z = (1 - tw) * x + tw * y
        if self.add_noise and self.noise_scale > 0:
            z = z + torch.randn_like(z) * self.noise_scale * (1 - tw)

        # [增广] 条件向量随网络输入注入；aug_vec 为 None（toy/无增广）时走原分支，toy Gen 无 aug 参数
        if aug_vec is not None:
            d_pred = self.model(z, t, x, aug=aug_vec)
        else:
            d_pred = self.model(z, t, x)
        # ctx.aug 供 losses._model 在 boundary/consistency/smooth_reg 内统一注入同一向量
        ctx = LossContext(model=self.model, x=x, y=y, z=z, t=t,
                          d_pred=d_pred, d_target=y - z, device=dev, aug=aug_vec)
        return self.loss_manager.compute(ctx)

    # ================= 采样 =================
    @torch.no_grad()
    def sample(self, cond: torch.Tensor, sample_steps: Optional[int] = None,
               return_traj: bool = False
               ) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, List[torch.Tensor]]]:
        # [增广] 不传 aug：aug_mlp 为 bias=False 时，None 与训练分布中的零向量严格等价
        n = sample_steps or self.num_sample_steps
        z = cond.clone()
        traj = [z.clone()] if return_traj else None
        for k in range(n):                     # n=1 时：t=0、系数 1/1=1，自动退化为单步直达
            t = torch.full((cond.size(0), 1), k / n, device=cond.device)
            z = z + self.model(z, t, cond) / (n - k)
            if return_traj:
                traj.append(z.clone())
        if return_traj:
            return z, n, traj
        return z, n