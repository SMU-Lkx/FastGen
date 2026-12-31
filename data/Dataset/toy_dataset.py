# data/Dataset/toy_dataset.py
"""
BDF 配对 Toy 数据集（点分布版，螺旋 -> 双月）v2
================================================
用于 BDF（Bridge Displacement Flow）框架的 toy 验证阶段。
与 NCCT2CTA (3D patch) 的接口对齐：
  - batch['cond']   : 源点 x  (B, 2)
  - batch['target'] : 目标点 y (B, 2)，与 x 按索引一一配对
  - t / z_t / 位移监督 由训练器在训练时采样，数据集只提供配对

v2 变更（对齐真实配对数据）：
  - 螺旋 2.5 圈 -> 1.5 圈：臂距 1.3σ -> 2.3σ，消除圈数歧义（配对不再空间缠绕）
  - 生成函数返回原始坐标，归一化统一由数据集完成（合并归一化，源/目标同一坐标系）
  - 新增 misalign_std（默认启用 0.1）：目标空间错位，模拟真实配准残差
        （NCCT/CTA 不同时空采集，配准后残余的错位；只扰动 y，每份数据一种固定错法）
  - 新增 pair_noise（默认 0，预留）：值域配对噪声，一对多难度轴

split 语义（对齐医学影像三段式）：
  train/val : 同一 gen_seed 生成、按 val_ratio 互补切分（内部测试）
  test      : gen_seed+1 独立采样、同分布不重叠（外部测试的 toy 对应）

自检：
  python toy_dataset.py  # 画出配对连线图，目检一一对应
"""
from typing import List, Optional, Dict
import numpy as np
import torch
from torch.utils.data import Dataset


# ============================================================
# 分布生成（返回原始坐标，不做归一化）
# ============================================================
def generate_spiral(n_points: int = 2000,
                    noise: float = 0.12,
                    seed: int = 42) -> np.ndarray:
    """双阿基米德螺旋 1.5 圈：[左支 n/2; 右支 n/2]。
    臂距 2πb = 0.27 ≈ 2.3σ，圈带清晰可分（v1 的 5π/2.5 圈为 1.3σ，歧义病态）。"""
    rng = np.random.RandomState(seed)
    n = n_points // 2
    theta = np.linspace(0, 3 * np.pi, n)
    a, b = 0.3, 0.4 / (3 * np.pi)               # b 同比缩放，外径 r_max 保持 0.7
    r = a + b * theta
    x1 = np.stack([-1.2 + r * np.cos(theta), r * np.sin(theta)], 1)
    x2 = np.stack([ 1.2 + r * np.cos(theta + np.pi), r * np.sin(theta + np.pi)], 1)
    return np.vstack([x1, x2]) + rng.randn(n_points, 2) * noise


def generate_moon(n_points: int = 2000,
                  noise: float = 0.05,
                  seed: int = 42) -> np.ndarray:
    """双月分布：[外月 n/2; 内月 n/2]。
    注意：make_moons 默认 shuffle=True 会打乱索引、破坏与 spiral 的一一配对，
          这里固定 shuffle=False，配对关系 = 索引对应。"""
    from sklearn.datasets import make_moons
    y, _ = make_moons(n_samples=n_points, noise=noise,
                      random_state=seed, shuffle=False)
    return y


# 生成器注册表：后续扩展 toy 分布（gaussian / checkerboard...）在此添加
SOURCE_GENERATORS = {
    'spiral': generate_spiral,
}
TARGET_GENERATORS = {
    'moon': generate_moon,
}


# ============================================================
# 配对 Toy 数据集
# ============================================================
class ToyPairDataset(Dataset):
    """
    BDF 配对 toy 数据集

    Args (全部由配置文件驱动):
        n_samples     : 配对样本总数
        source_dist   : 源分布名，'spiral'
        target_dist   : 目标分布名，'moon'
        source_noise  : 源分布噪声水平
        target_noise  : 目标分布噪声水平
        scale         : 归一化尺度（合并归一化后的缩放倍率）
        seed          : 随机种子（数据内容 / train-val 切分 / test 独立采样同源数值）
        val_ratio     : 验证集比例（内部切分）
        split         : 'train' / 'val' / 'test'
        sampler       : 可选外部索引列表；None 时使用内部切分（默认 None）
        augment       : 是否对配对加同一随机平移（保持配准，对齐 NCCT2CTA 语义）
        augment_prob  : 增强概率
        augment_shift : 平移幅度（标准化坐标下）
        misalign_std  : 目标空间错位 σ（归一化坐标）。模拟真实配准残差：
                        只扰动 y，每份数据一种固定错法（同一随机流），
                        对应"一次配准的残差场"，默认 0.1 ≈ 数据散布的 4%；0 = 完美对齐
        pair_noise    : 值域配对噪声 σ（预留的一对多难度轴），默认 0.0（关闭）
    """

    def __init__(self,
                 n_samples: int = 2000,
                 source_dist: str = 'spiral',
                 target_dist: str = 'moon',
                 source_noise: float = 0.12,
                 target_noise: float = 0.05,
                 scale: float = 2.5,
                 seed: int = 42,
                 val_ratio: float = 0.2,
                 split: str = 'train',
                 sampler: Optional[List[int]] = None,
                 augment: bool = False,
                 augment_prob: float = 0.5,
                 augment_shift: float = 0.1,
                 misalign_std: float = 0.1,
                 pair_noise: float = 0.0):
        super().__init__()
        assert split in ('train', 'val', 'test'), f"split 必须是 train/val/test，得到 {split}"
        self.split = split
        self.augment = augment
        self.augment_prob = augment_prob
        self.augment_shift = augment_shift

        # 增强专用 RNG：独立流、与全局/模型初始化解耦（同种子数值，实例独立）
        self.rng = np.random.RandomState(seed)

        # ---- 生成原始配对数据（索引即配对关系）；test 用 seed+1 独立采样，同分布 ----
        gen_seed = seed if split != 'test' else seed + 1
        x_raw = SOURCE_GENERATORS[source_dist](n_samples, source_noise, gen_seed)
        y_raw = TARGET_GENERATORS[target_dist](n_samples, target_noise, gen_seed)

        # ---- 合并归一化：源/目标置于同一坐标系（保持真实相对布局，为 misalign 提供基准）----
        xy = np.concatenate([x_raw, y_raw], 0)
        mean = xy.mean(0)
        std = xy.std(0)
        self.x = ((x_raw - mean) / std * scale).astype(np.float32)
        self.y = ((y_raw - mean) / std * scale).astype(np.float32)

        # ---- 空间错位（misalign）：只动 y，固定错法，模拟真实配准残差 ----
        if misalign_std > 0:
            mis_rng = np.random.RandomState(gen_seed)
            self.y = self.y + mis_rng.randn(n_samples, 2).astype(np.float32) * misalign_std

        # ---- 值域配对噪声（pair_noise，预留一对多轴，默认关闭）----
        if pair_noise > 0:
            pn_rng = np.random.RandomState(gen_seed)
            self.y = self.y + pn_rng.randn(n_samples, 2).astype(np.float32) * pair_noise

        # ---- 索引：test 全量做测试池；sampler 优先；否则内部互补切分 ----
        if split == 'test':
            self.indices = np.arange(n_samples)
        elif sampler is not None:
            self.indices = np.asarray(sampler)
        else:
            rng = np.random.RandomState(seed)          # 切分 perm 用 seed，保证 train/val 互补
            perm = rng.permutation(n_samples)
            n_val = max(1, int(n_samples * val_ratio))
            self.indices = perm[n_val:] if split == 'train' else perm[:n_val]

    # ---- 与 NCCT2CTA 对齐的接口 ----
    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        i = self.indices[idx]
        x, y = self.x[i].copy(), self.y[i].copy()

        # 配对增强：对 (x, y) 加同一扰动（位移 y-x 不变，对齐 NCCT2CTA 平移增强）
        if self.augment and self.rng.rand() < self.augment_prob:
            shift = self.rng.randn(2).astype(np.float32) * self.augment_shift
            x += shift
            y += shift

        return {
            'cond': torch.from_numpy(x),      # (2,) 源点
            'target': torch.from_numpy(y),    # (2,) 配对目标点（含错位/噪声）
            'pair_idx': i,                    # 调试用：原始配对索引
        }

    def on_epoch_end(self):
        """接口对齐 NCCT2CTA（toy 数据无缓存/无 patch 重采样，无需操作）"""
        pass


# ============================================================
# 自检：画配对连线图，目检一一对应
# ============================================================
if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ds = ToyPairDataset(n_samples=2000, split='train')
    x, y = ds.x, ds.y

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax in axes:
        ax.scatter(x[:, 0], x[:, 1], c='#9aa5b1', s=8, alpha=0.35, label='source (spiral)')
        ax.scatter(y[:, 0], y[:, 1], c='#7fc97f', s=8, alpha=0.35, label='target (moon)')
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)

    idx = np.arange(0, len(x), 40)   # 抽样画线
    for i in idx:
        axes[1].annotate('', xy=y[i], xytext=x[i],
                         arrowprops=dict(arrowstyle='->', color='gray', alpha=0.45, lw=0.8))
    axes[0].set_title('ToyPairDataset: distributions')
    axes[1].set_title('pairing check (index-aligned, misaligned)')

    out = 'toy_dataset_check.png'
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f'saved: {out} | split={ds.split} size={len(ds)} | pool={len(ds.x)}')