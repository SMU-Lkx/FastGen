# util/build_utils.py
"""实验对象工厂：配置 -> 实例。新增网络/数据集类型时在此注册，训练脚本零改动。"""
from types import SimpleNamespace
import torch


def to_namespace(d):
    """嵌套 dict -> 属性命名空间（cfg.save_name 式访问）"""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: to_namespace(v) for k, v in d.items()})
    return d


def as_dict(obj):
    """命名空间/None -> dict（BDF 构造统一收 dict，LossManager 内部按 dict 遍历）"""
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    return {k: as_dict(v) for k, v in vars(obj).items()}


def build_net(cfg):
    if cfg.model_name == 'MLPPoint':
        from Models.Generator.Generator import Gen
        return Gen(in_dim=cfg.in_dim, out_dim=cfg.out_dim,
                   hidden_dim=cfg.hidden_dim, n_layers=cfg.n_layers)
    if cfg.model_name == 'Unet2D':
        # 全基线共享 2D backbone（Models/Generator/）：差异只允许在损失与采样器
        # [增广] aug_dim 不在 yaml 手填：由 build_augment_pipe 从 cfg.augment_pipe 块
        #        推导（pipe.label_dim 被块的开关组合唯一决定）；未配置 augment_pipe 则无增广条件。
        #        EDM 封装类另有 assert net.aug_dim == pipe.label_dim 守卫推导链条
        from Models.Generator.Unet2D import Unet2D
        from util.augment import build_augment_pipe
        pipe = build_augment_pipe(cfg)
        aug_dim = pipe.label_dim if pipe is not None else 0
        return Unet2D(in_channels=cfg.in_channels, out_channels=cfg.out_channels,
                      base_channels=cfg.base_channels, n_layers=cfg.n_layers,
                      aug_dim=aug_dim)
    raise NotImplementedError(f"未知网络: {cfg.model_name}（在 build_net 中注册）")


def build_dataset(cfg, split):
    if cfg.dataset_name == 'ToyPair':
        from data.Dataset.toy_dataset import ToyPairDataset
        return ToyPairDataset(
            n_samples=cfg.n_samples, source_dist=cfg.source_dist,
            target_dist=cfg.target_dist, source_noise=cfg.source_noise,
            target_noise=cfg.target_noise, scale=cfg.scale, seed=cfg.seed,
            val_ratio=cfg.val_ratio, split=split, sampler=None,
            augment=cfg.augment if split == 'train' else False,  # 增强只作用于 train；
            # val/test 必须干净，否则每轮可视化/验证都在抖动数据上重采样（配对扰动无偏但增噪）
            augment_prob=cfg.augment_prob,
            augment_shift=cfg.augment_shift,
            misalign_std=cfg.misalign_std, pair_noise=cfg.pair_noise)
    if cfg.dataset_name == 'Facades':
        # [增广] 数据集永远返回干净配对数据；增广统一由 util.augment.AugmentPipe 在训练期接管
        from data.Dataset.I2I_dataset import Facades
        return Facades(
            data_root=cfg.data_root, split=split,
            img_size=cfg.img_size, cond_side=cfg.cond_side)
    raise NotImplementedError(f"未知数据集: {cfg.dataset_name}（在 build_dataset 中注册）")


def build_optimizer(cfg, params):
    return torch.optim.Adam(params, lr=cfg.lr, betas=tuple(cfg.betas))