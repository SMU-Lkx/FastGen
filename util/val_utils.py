# util/val_utils.py
"""
训练期统一验证指标库：MAE / MSE / RMSE / PSNR / SSIM / LPIPS / GMSD / BRISQUE。
所有模型训练脚本的 eval_sampling 共用本模块，保证指标实现唯一、口径统一；
将来新增指标（含无参考指标如 DINO 云距离）在此登记，不散落在各训练脚本。

设计约定：
- 输入 pred/target 均为 (B, C, H, W)、取值域 [-1,1]；
- MAE/MSE/RMSE/PSNR/SSIM/GMSD/BRISQUE 转到 [0,1] 域计算（data_range=1.0），
  LPIPS 遵循官方包约定直接输入 [-1,1]（其内部自行做 (x+1)/2 与 ImageNet 归一化）；
- 每个指标函数独立可调用（分开或组合均可），返回逐样本计算后的 batch 均值标量；
- 像素差指标（MAE/MSE/RMSE）为定义式直算（无公式变体），PSNR/SSIM/GMSD/BRISQUE
  用 piq（SSIM 为 Wang et al. 标准公式、高斯窗 11x11 σ=1.5；GMSD 为梯度相似度，
  BRISQUE 为无参考自然图像统计），LPIPS 用官方 lpips 包（net='vgg'，
  与 CM 训练损失 _loss_fn 所用网络一致）；
- BRISQUE 为无参考指标：target 不参与计算，仅评估 pred 自身的自然度
  （模糊/人工痕迹会被直接惩罚，不偏向条件均值回归）；签名保持 (pred, target)
  仅为与注册表调用方式一致；
- 跨 batch 累加统一走 MetricsManager（逐样本加权平均），训练脚本不手写累加逻辑；
- 依赖假定已安装（piq / lpips），缺失即报错终止进程，不做降级兜底。
- BRISQUE 首次调用需联网下载 piq 的拟合参数文件（缓存在
  ~/.cache/torch/hub/checkpoints/），之后离线可用；服务器无外网时手动下载到该目录即可。
"""
import torch
import piq
from lpips import LPIPS

_lpips_net = None  # LPIPS 懒加载单例（预训练权重只下载一次）


def _to_unit(pred: torch.Tensor, target: torch.Tensor):
    """[-1,1] -> [0,1]，供像素域指标使用。"""
    return (pred * 0.5 + 0.5).clamp(0, 1), (target * 0.5 + 0.5).clamp(0, 1)


# ---------------------------------------------------------------- 单指标函数（均可独立调用）
def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """逐样本平均绝对误差（[0,1] 域）的 batch 均值。"""
    p, t = _to_unit(pred, target)
    return (p - t).abs().flatten(1).mean(dim=1).mean().item()


def mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """逐样本均方误差（[0,1] 域）的 batch 均值。"""
    p, t = _to_unit(pred, target)
    return ((p - t) ** 2).flatten(1).mean(dim=1).mean().item()


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """逐样本均方根误差（[0,1] 域）的 batch 均值。"""
    p, t = _to_unit(pred, target)
    return ((p - t) ** 2).flatten(1).mean(dim=1).sqrt().mean().item()


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """逐样本 PSNR（[0,1] 域，data_range=1.0，piq 实现）的 batch 均值。"""
    p, t = _to_unit(pred, target)
    return piq.psnr(p, t, data_range=1.0, reduction='none').mean().item()


def ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """逐样本 SSIM（[0,1] 域，data_range=1.0，piq 实现）的 batch 均值。"""
    p, t = _to_unit(pred, target)
    return piq.ssim(p, t, data_range=1.0, reduction='none').mean().item()


def lpips(pred: torch.Tensor, target: torch.Tensor, net: str = 'vgg') -> float:
    """逐对 LPIPS（官方 lpips 包，输入域 [-1,1]）的 batch 均值。

    net: 'vgg'（默认，与 CM 训练损失一致）| 'alex' | 'squeeze'。
    """
    global _lpips_net
    if _lpips_net is None:
        _lpips_net = LPIPS(net=net, verbose=False)
    if next(_lpips_net.parameters()).device != pred.device:
        _lpips_net.to(pred.device)
    return _lpips_net(pred.clamp(-1, 1), target.clamp(-1, 1)).mean().item()


def gmsd(pred: torch.Tensor, target: torch.Tensor) -> float:
    """逐样本 GMSD 梯度相似度（[0,1] 域，piq 实现，越小越好）的 batch 均值。

    全参考指标，但对均值回归导致的细节糊化敏感（梯度结构丢失即上升），
    与 PSNR/SSIM 的“像 GT”口径互补。
    """
    p, t = _to_unit(pred, target)
    return piq.gmsd(p, t, data_range=1.0, reduction='none').mean().item()


def brisque(pred: torch.Tensor, target: torch.Tensor = None) -> float:
    """逐样本 BRISQUE 无参考自然图像质量（[0,1] 域，piq 实现，越小越好）的 batch 均值。

    target 不参与计算（无参考指标的设计如此，非疏漏）；签名保留 target
    仅为与注册表 (pred, target) 调用方式一致。首次调用需联网下载拟合参数。
    """
    p, _ = _to_unit(pred, pred)
    return piq.brisque(p, data_range=1.0, reduction='none').mean().item()


METRIC_FNS = {'mae': mae, 'mse': mse, 'rmse': rmse, 'psnr': psnr, 'ssim': ssim,
              'lpips': lpips, 'gmsd': gmsd, 'brisque': brisque}


# ---------------------------------------------------------------- 组合调用
def paired_metrics(pred: torch.Tensor, target: torch.Tensor,
                   metrics=('mae', 'mse', 'rmse', 'psnr', 'ssim', 'lpips',
                            'gmsd', 'brisque')) -> dict:
    """按名调用子集指标，返回 {name: batch 均值}。metrics 传空 tuple 返回空 dict。

    注意 brisque 为无参考指标，target 不参与计算（签名仅为统一调用方式）。
    """
    return {n: METRIC_FNS[n](pred, target) for n in metrics}


# ---------------------------------------------------------------- 跨 batch 累加器
class MetricsManager:
    """跨 batch 累加逐样本验证指标，按样本数加权平均（epoch 末 compute 取均值）。

    Args:
        metrics: 指标名列表（默认全部八个，含无参考的 brisque，它不依赖
            target）；未知名称立即 KeyError 终止。
    用法：
        mgr = MetricsManager(['rmse', 'psnr', 'ssim', 'lpips', 'gmsd', 'brisque'])
        for batch in dl:
            mgr.update(pred, target)
        res = mgr.compute()   # {'rmse': ..., ...}
        mgr.reset()
    """

    def __init__(self, metrics=('mae', 'mse', 'rmse', 'psnr', 'ssim', 'lpips',
                                'gmsd', 'brisque')):
        self.metrics = list(metrics)
        self._sum = {n: 0.0 for n in self.metrics}
        self._cnt = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """累加一个 batch 的各指标逐样本均值（按 batch 内样本数加权）。"""
        b = pred.size(0)
        for n in self.metrics:
            self._sum[n] += METRIC_FNS[n](pred, target) * b
        self._cnt += b

    def compute(self) -> dict:
        """返回 {name: 加权平均}；未 update 过任何 batch 时各指标为 0.0。"""
        return {n: self._sum[n] / max(self._cnt, 1) for n in self.metrics}

    def reset(self):
        self._sum = {n: 0.0 for n in self.metrics}
        self._cnt = 0