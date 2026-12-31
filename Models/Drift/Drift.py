# Models/Drift/Drift.py
"""
Drift 条件生成基线（Deng et al., NeurIPS 2026, lambertae/drifting）配对条件版。
官方【建模】移植：漂移场 V_{p,q} = V_p^+ - V_q^-（mean-shift 吸引/排斥），
训练目标 loss = MSE(z, sg(z + V))（值 ≈ ||V||^2，官方 Fig.4 的监控曲线），
推理 = 单次前向（原生 1-NFE）。

漂移场实现为 drift_loss.py 的忠实 PyTorch 移植：
  - L2 距离（非平方）；双轴 softmax 几何平均 A = sqrt(A_row * A_col)；
  - 仅屏蔽"自身"一对（候选之间互相可见 = 排斥项来源）；
  - 特征归一化 scale = 批内平均距离（附录 A.6），核温度 R 作用于归一化距离；
  - 多温度：每个 R 的力先除以自身 RMS 再加和（官方实现细节）。

条件化（论文无源条件翻译，此处为配对移植，对应官方 class-conditional 批结构）：
  每个源样本 x_i = 一个条件组：K 个噪声候选共享同一配对正样本 y_i（吸引），
  组内候选互相排斥。CFG 关闭（gamma=0，等价官方 alpha=1 时负样本权重为 0），
  故不传 fixed_neg。

与矩阵其余基线的两处有注记偏离（公平性优先）：
  - EMA 用框架统一 beta=0.95（官方 0.999，配合其 10 万步训练）；
  - Gen 以 (eps, t=0, x) 同构输入（Drift 无时间维，t 通道恒零），
    in_dim=5 与其余基线参数量逐位一致。

图像版适配（facades 等 2D 数据，2026-12-21）：
  - _gen 按样本形状 S=(C,H,W) 处理（点数据 S=(2,) 走原路径，行为不变）；
  - 漂移场的距离/einsum 在展平空间 D=C*H*W 计算（cdist 只接受 trailing 向量维），
    网络前向在图像形状进行；toy 点数据的 D=2 两种情况数学等价。

[增广] 传入 augment_pipe (util.augment.AugmentPipe) 时，训练前对 (cond, target) 做配对增广，
  条件向量随 _gen 注入并按候选维 B*K 广播（与 cond 相同的扩展方式）；aug_mlp 为
  bias=False，采样时不传向量（None）与训练分布中的零向量严格等价，sample 零改动。
  eval 时 maybe_augment 恒等返回。

接口对齐 BDF/RegGen：forward(cond, target) -> (loss, loss_dict)；
                    sample(cond, sample_steps, return_traj) -> (samples, nfe[, traj])（恒 1 步）。
"""
from typing import Optional, Tuple, Dict, List, Union
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from util.augment import AugmentMixin      # [增广] 框架级统一增广入口（训练期生效，eval 自动关闭）


class Drift(AugmentMixin, nn.Module):
    def __init__(self, model: nn.Module,          # Generator（外置构造传入；in_dim=5: eps+t0+x）
                 K: int = 8,                      # 每条件组候选数（官方 gen_per_label=64；K=8 为 toy 批内版）
                 R_list: Tuple[float, ...] = (0.02, 0.05, 0.2),  # 核温度（官方默认，作用于归一化距离）（即影响半径）
                 augment_pipe=None):              # [增广] AugmentPipe；None=不启用（toy/旧实验）
        super().__init__()
        self.model = model
        self.K = K
        self.R_list = R_list
        self.num_sample_steps = 1                 # 接口对齐字段；Drift 原生单步
        # [增广] 与 EDM/BDF/RegGen 同款守卫：网络条件向量宽度必须等于 pipe 维度
        self.augment_pipe = augment_pipe
        if augment_pipe is not None:
            assert getattr(model, 'aug_dim', 0) == augment_pipe.label_dim, \
                f'net.aug_dim={getattr(model, "aug_dim", 0)} 与 augment_pipe.label_dim={augment_pipe.label_dim} 不一致'

    def _gen(self, eps: torch.Tensor, cond: torch.Tensor,
             aug: Optional[torch.Tensor] = None) -> torch.Tensor:
        """eps: [B, K, *S] / cond: [B, *S] -> 候选 [B, K, *S]（t 通道恒零）
        S = 样本形状（点数据 (2,)，图像 (3, H, W)）——网络前向按 S 进行。
        [增广] aug: (B, aug_dim) 条件向量，与 cond 同样广播到 B*K 后随候选注入；
        None（toy/采样）走原分支。"""
        B, K = eps.shape[0], eps.shape[1]
        shape = tuple(cond.shape[1:])
        eps_f = eps.reshape(B * K, *shape)
        cond_f = cond[:, None].expand(B, K, *shape).reshape(B * K, *shape)
        t0 = torch.zeros(B * K, 1, device=eps.device)
        if aug is not None:                       # [增广] 候选共享同一条件组的增广条件向量
            aug_f = aug[:, None].expand(B, K, aug.shape[1]).reshape(B * K, aug.shape[1])
            return self.model(eps_f, t0, cond_f, aug=aug_f).view(B, K, *shape)
        return self.model(eps_f, t0, cond_f).view(B, K, *shape)

    def _drift_field(self, z: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """官方 drift_loss.py 移植。z: [B,K,D] 候选（detached 参与场计算），y: [B,1,D] 正样本。
        返回 (force, z_scaled, scale_in)：force 为各温度归一化力之和（scaled 空间）。"""
        B, K, D = z.shape
        z_sg = z.detach()  # stopgrad的候选分布z 对应 x = f(ε) ~ q
        targets = torch.cat([z_sg, y], dim=1)  # [B, K+1, D] （为方便距离计算而拼接）
        dist = torch.cdist(z_sg, targets)  # 统计z_sg中各点与 [z_sg其余点(负样本)以及目标正样本y分布中各点] 的 L2 成对距离
        scale = dist.mean(dim=(1, 2), keepdim=True)  # [B,1,1] 批内平均距离
        scale_in = (scale / math.sqrt(D)).clamp(min=1e-3)  # 坐标归一化尺度
        z_s = z / scale_in
        targets_s = targets / scale_in
        dist_n = dist / scale.clamp(min=1e-3)  # 距离归一化
        self_mask = torch.eye(K, dtype=torch.bool, device=z.device)  # 避免候选点与自身计算，因此屏蔽对角线元素
        # 使掩码表self_mask与距离表dist_n一样宽，才能计算
        self_mask = torch.cat([self_mask, torch.zeros(K, y.shape[1], dtype=torch.bool, device=z.device)], dim=1)
        dist_n = dist_n.masked_fill(self_mask[None].expand(B, -1, -1), 100.0)  # 对角线距离填最大（使与自身的权重为0） 官方 mask_val=100
        force = torch.zeros_like(z_s)

        for R in self.R_list:  # 用不同的范围半径计算吸力/斥力
            logits = -dist_n / R  # 归一化距离 = 亲和度得分
            aff = (logits.softmax(dim=-1) * logits.softmax(dim=-2)).clamp(min=1e-6).sqrt()  # affinity亲和度
            aff_neg, aff_pos = aff[:, :, :K], aff[:, :, K:]        # 候选(排斥) / 正样本(吸引)
            r_neg = -aff_neg * aff_pos.sum(dim=-1, keepdim=True)   # 负样本排斥力=-负样本亲和度*吸引质量(aff_pos.sum)
            r_pos = aff_pos * aff_neg.sum(dim=-1, keepdim=True)    # 正样本吸引力=正样本亲和度*吸引质量(aff_neg.sum)
            coeff = torch.cat([r_neg, r_pos], dim=2)  # [B, K, K+1]
            F_R = torch.einsum('biy,byx->bix', coeff, targets_s)  # 力 = 各方向位移的加权和
            f_norm = F_R.pow(2).mean()  # 力的均方强度
            force = force + F_R / f_norm.clamp(min=1e-8).sqrt()  # 漂移场 V_{p,q}(·) = 上一步漂移场 + 当前的合力（归一化）
        return force, z_s, scale_in

    # ================= 训练 step（官方训练目标：z 回归向 sg(z+V)） =================
    def forward(self, cond: torch.Tensor, target: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, dev = cond.size(0), cond.device
        # [增广] 训练期配对增广（几何共享参数/像素只动 target）；eval 时恒等返回 aug_vec=None
        cond, target, aug_vec = self.maybe_augment(cond, target)
        # 每条件 K 个候选噪声（形状与 cond 相同；点数据 (2,)，图像 (3,H,W)）
        eps = torch.randn(B, self.K, *cond.shape[1:], device=dev)
        z = self._gen(eps, cond, aug_vec)                           # [B, K, *S]
        zf = z.flatten(2)                                           # [B, K, D] 场在展平空间计算
        y = target.flatten(1).unsqueeze(1)                        # [B, 1, D] 配对正样本
        force, z_s, scale_in = self._drift_field(zf, y)
        goal = (z_s.detach() + force).detach()
        loss = F.mse_loss(zf / scale_in, goal)
        return loss, {'drift': loss.item(), 'scale': float(scale_in.mean().item()),
                      'total': loss.item()}

    # ================= 采样（原生 1-NFE：eps -> f(eps, x)） =================
    @torch.no_grad()
    def sample(self, cond: torch.Tensor, sample_steps: Optional[int] = None,
               return_traj: bool = False
               ) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, List[torch.Tensor]]]:
        # [增广] 不传 aug：aug_mlp 为 bias=False 时，None 与训练分布中的零向量严格等价
        eps = torch.randn_like(cond).unsqueeze(1)                   # [B, 1, *S]
        out = self._gen(eps, cond).squeeze(1)                     # [B, *S]
        if return_traj:
            return out, 1, [eps.squeeze(1), out]
        return out, 1