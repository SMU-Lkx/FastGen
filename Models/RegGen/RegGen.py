# Models/RegGen/RegGen.py
"""
RegGen 配对回归生成基线：f_theta(x) 直接回归配对目标点，loss = MSE(f(x), y)。
接口与 BDF 完全对齐：forward(cond, target) -> (loss, loss_dict)；
                    sample(cond, sample_steps, return_traj) -> (samples, nfe) 或 (samples, nfe, traj)。
网络复用 Models.BDF.Generator.Gen（5->2 结构，hidden_dim x n_layers 同配置），
以 (x, t=0, x) 喂入：桥/时间通道恒零，信息只来自源点 x，
与 BDF 同架构同参数量，保证对比公平（build_utils 零改动）。

监督目标 = 条件均值 E[y|x]，正是 BDF boundary 分量 t=0 端的监督，
故 val MSE / nfe_1 与 BDF 的 boundary / 单步口径直接可比。

[增广] 传入 augment_pipe (util.augment.AugmentPipe) 时，训练前对 (cond, target) 做配对增广，
  条件向量随网络调用注入；aug_mlp 为 bias=False，采样时不传向量（None）与训练分布中的
  零向量严格等价，sample 路径零改动。eval 时 maybe_augment 恒等返回。

不需要 LossManager（单项损失内联）；未来若加损失项再引入注册。
"""
from typing import Optional, Tuple, Dict, List, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from util.augment import AugmentMixin      # [增广] 框架级统一增广入口（训练期生效，eval 自动关闭）


class RegGen(AugmentMixin, nn.Module):
    def __init__(self, model: nn.Module,          # Generator（外置构造传入）
                 num_sample_steps: int = 1,       # 接口对齐字段；回归模型恒单步
                 augment_pipe=None):              # [增广] AugmentPipe；None=不启用（toy/旧实验）
        super().__init__()
        self.model = model
        self.num_sample_steps = num_sample_steps
        # [增广] 与 EDM/BDF 同款守卫：网络条件向量宽度必须等于 pipe 维度
        self.augment_pipe = augment_pipe
        if augment_pipe is not None:
            assert getattr(model, 'aug_dim', 0) == augment_pipe.label_dim, \
                f'net.aug_dim={getattr(model, "aug_dim", 0)} 与 augment_pipe.label_dim={augment_pipe.label_dim} 不一致'

    def _predict(self, cond: torch.Tensor, aug: Optional[torch.Tensor] = None) -> torch.Tensor:
        """以 (x, 0, x) 喂入同构网络，等价于纯 x 回归；aug 非 None 时注入增广条件向量"""
        t0 = torch.zeros(cond.size(0), 1, device=cond.device)
        if aug is not None:                       # [增广] toy Gen 无 aug 参数，None 走原分支
            return self.model(cond, t0, cond, aug=aug)
        return self.model(cond, t0, cond)

    # ================= 训练 step =================
    def forward(self, cond: torch.Tensor, target: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # [增广] 训练期配对增广（几何共享参数/像素只动 target）；eval 时恒等返回 aug_vec=None
        cond, target, aug_vec = self.maybe_augment(cond, target)
        loss = F.mse_loss(self._predict(cond, aug_vec), target)
        return loss, {'mse': loss.item(), 'total': loss.item()}

    # ================= 采样（回归 = 单步直达；轨迹为 [x, pred] 两点） =================
    @torch.no_grad()
    def sample(self, cond: torch.Tensor, sample_steps: Optional[int] = None,
               return_traj: bool = False
               ) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, List[torch.Tensor]]]:
        # [增广] 不传 aug：aug_mlp 为 bias=False 时，None 与训练分布中的零向量严格等价
        pred = self._predict(cond)
        if return_traj:
            return pred, 1, [cond.clone(), pred.clone()]
        return pred, 1