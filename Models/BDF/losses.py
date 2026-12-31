# Models/BDF/losses.py
"""
BDF 五项损失（纯函数，输入统一为 LossContext）。
每个函数只从 ctx 取所需字段，可独立单测：
  - 真解 D*=(1-t)(y-x) 下 boundary_loss / consistency_loss 恒为 0
[增广] ctx.aug 为 AugmentPipe 条件向量（BDF.forward 注入；toy/无增广时为 None）。
  所有网络调用统一走 _model 出口：向量非 None 则注入（Unet2D），None 则原样调用
  （toy Gen 无 aug 参数，不受影响）。
"""
import torch
import torch.nn.functional as F


def _model(ctx, z, t, x):
    """[增广] 统一网络调用出口：有增广条件向量则注入，无则原样调用（toy Gen 兼容）"""
    aug = getattr(ctx, 'aug', None)
    if aug is not None:
        return ctx.model(z, t, x, aug=aug)
    return ctx.model(z, t, x)


def bridge_loss(ctx):
    """桥损失：中间点剩余位移回归（监督主体）"""
    return F.mse_loss(ctx.d_pred, ctx.d_target)


def boundary_loss(ctx):
    """边界条件：t=0 预测全程位移（=直接监督单步推理）；t=1 预测零剩余"""
    B, dev = ctx.x.size(0), ctx.x.device
    t0 = torch.zeros(B, 1, device=dev)
    mse0 = F.mse_loss(_model(ctx, ctx.x, t0, ctx.x), ctx.y - ctx.x)   # [增广] 统一出口
    t1 = torch.ones(B, 1, device=dev)
    mse1 = F.mse_loss(_model(ctx, ctx.y, t1, ctx.x), torch.zeros_like(ctx.y))
    return mse0 + mse1


def consistency_loss(ctx):
    """不动点方程：总位移 = 已走一小段 + 剩余（目标端 stopgrad）"""
    delta = torch.rand_like(ctx.t) * (1 - ctx.t)
    t2 = ctx.t + delta
    tw2 = t2.view(t2.size(0), *([1] * (ctx.x.ndim - 1)))
    z2 = (1 - tw2) * ctx.x + tw2 * ctx.y
    d2_pred = _model(ctx, z2, t2, ctx.x)                 # [增广] 统一出口
    dz = z2 - ctx.z                      # 与 v4.x 一致：z2 为干净插值点
    return F.mse_loss(ctx.d_pred, (dz + d2_pred).detach())


def smooth_reg_loss(ctx):
    """位移场对 z 的雅可比惩罚（外推稳定器）；prob 控制施加频率"""
    if torch.rand(1).item() > ctx.cfg.get('prob', 0.2):
        return torch.zeros((), device=ctx.x.device)
    if not torch.is_grad_enabled():            # no_grad 上下文（验证/采样）跳过
        return torch.zeros((), device=ctx.x.device)
    z_req = ctx.z.detach().requires_grad_(True)
    d = _model(ctx, z_req, ctx.t, ctx.x)               # [增广] 统一出口
    grad = torch.autograd.grad(d, z_req, torch.ones_like(d),
                               create_graph=False, retain_graph=False)[0]
    return (grad ** 2).sum(dim=1).mean()


def mmd_loss(ctx):
    """桥中点落点分布 vs 目标分布 的（有偏）MMD"""
    pred, target = ctx.z + ctx.d_pred, ctx.y
    sigma = ctx.cfg.get('sigma', 2.0)
    p2 = (pred ** 2).sum(1, keepdim=True)
    t2 = (target ** 2).sum(1, keepdim=True)
    K_pp = torch.exp(-(p2 + p2.T - 2 * pred @ pred.T) / (2 * sigma ** 2))
    K_tt = torch.exp(-(t2 + t2.T - 2 * target @ target.T) / (2 * sigma ** 2))
    K_pt = torch.exp(-(p2 + t2.T - 2 * pred @ target.T) / (2 * sigma ** 2))
    return K_pp.mean() + K_tt.mean() - 2 * K_pt.mean()