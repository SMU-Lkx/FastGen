# data/Dataset/I2I_dataset.py
"""
Facades 配对 2D 图像数据集（pix2pix 打包格式）v2
================================================
用于 toy 点数据 -> 真实 2D 配对图像的过渡阶段（facades 草图 -> 照片）。
与 ToyPair / NCCT2CTA 的接口对齐：
  - batch['cond']   : 源图像 x  (3, H, W)，值域 [-1, 1]
  - batch['target'] : 目标图像 y (3, H, W)，与 x 按索引一一配对
  - t / z_t / 位移监督 由训练器在训练时采样，数据集只提供配对

数据格式（pix2pix 官方打包）：{root}/{split}/*.jpg 单张拼接图，
左半 / 右半分别为两类图像（本数据副本：左半 = 照片，右半 = 标签图）。
cond / target 由 cond_side 决定取哪一半；反向生成改 cond_side 即可。

split 语义（对齐 pix2pix 官方切分，与 ToyPair 的三段式对应）：
  train / val / test 直接使用数据目录自带的切分子目录（无内部再切分）。

归一化：RGB -> [-1, 1]（与 RF 基线 clip_range [-1, 1] 约定一致）。
[增广] 数据集不再包含任何增广代码（v2 起）：train/val/test 全部返回干净配对数据，
      数据增广统一由 util.augment.AugmentPipe 在训练期接管（框架级唯一增广来源，
      所有对比模型共享同一份 augment_pipe 配置以保证公平）。
随机种子：全部由外部 cfg.seed 传入（模型初始化 / 数据顺序同源，
      即 train_utils.setup_seed + DataLoader generator 共用 args.seed）。

自检：
  python I2I_dataset.py /home/longkaixing/NCCT_CTA/data/facades
  # 输出各 split 数量 + 保存配对目检图 image_pair_check.png（cond | target）
"""
from typing import Dict
import os, glob
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class Facades(Dataset):
    """
    Facades 配对 2D 图像数据集

    Args (全部由配置文件驱动):
        data_root     : 数据根目录（其下含 train/val/test 子目录）
        split         : 'train' / 'val' / 'test'

        img_size      : 输出边长 H=W（本数据打包图为 2H x H，切半后天然 H x H）
        cond_side     : 'left' / 'right'，哪一半是 cond（源 = 标签图/草图），
                        另一半即 target（照片）。本数据副本：照片在左、标签在右，
                        故 cond_side='right'。反向生成（照片 -> 标签）改 'left'。
    """

    def __init__(self,
                 data_root: str,
                 split: str = 'train',
                 img_size: int = 256,
                 cond_side: str = 'right'):
        super().__init__()
        assert split in ('train', 'val', 'test'), f"split 必须是 train/val/test，得到 {split}"
        assert cond_side in ('left', 'right'), f"cond_side 必须是 left/right，得到 {cond_side}"
        self.split = split
        self.img_size = int(img_size)
        self.cond_side = cond_side

        split_dir = os.path.join(data_root, split)
        assert os.path.isdir(split_dir), f"找不到切分目录: {split_dir}"

        exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
        self.files = sorted(f for e in exts for f in glob.glob(os.path.join(split_dir, e)))
        assert len(self.files) > 0, f"{split_dir} 下未找到任何图像"

    # ---- 单图加载：PIL -> (H, W, 3) float32 in [-1, 1] ----
    def _load(self, path: str) -> np.ndarray:
        img = Image.open(path).convert('RGB')
        w, h = img.size
        assert w == 2 * h, \
            f"packed 图宽度应为 2 倍高度（切半后正方），得到 {w}x{h}"
        if h != self.img_size:                       # 非标准尺寸时缩放到 2H x H
            img = img.resize((2 * self.img_size, self.img_size), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 127.5 - 1.0

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ab = self._load(self.files[idx])              # (H, 2H, 3)：左半照片，右半标签图
        half = ab.shape[1] // 2
        left, right = ab[:, :half, :], ab[:, half:, :]
        cond = right if self.cond_side == 'right' else left
        target = left if self.cond_side == 'right' else right

        return {
            'cond': torch.from_numpy(cond.transpose(2, 0, 1)),      # (3, H, W)
            'target': torch.from_numpy(target.transpose(2, 0, 1)),  # (3, H, W)
            'pair_idx': idx,
        }

    def on_epoch_end(self):
        """接口对齐 ToyPair / NCCT2CTA（本数据集无缓存，无需操作）"""
        pass


# ============================================================
# 自检：保存配对目检图（cond | target），目检方向正确
# ============================================================
if __name__ == '__main__':
    import sys
    from PIL import Image as PILImage

    root = sys.argv[1] if len(sys.argv) > 1 else '/home/longkaixing/NCCT_CTA/data/facades'
    n_show = 4
    rows = []
    for split in ('train', 'val', 'test'):
        ds = Facades(root, split=split, cond_side='right')
        print(f'{split}: {len(ds)} pairs | cond_side={ds.cond_side}')
        if split == 'train':
            for i in range(min(n_show, len(ds))):
                s = ds[i]
                pair = np.concatenate([
                    ((s['cond'].numpy().transpose(1, 2, 0) + 1) * 127.5).astype(np.uint8),
                    np.full((ds.img_size, 4, 3), 255, np.uint8),     # 白色分隔条
                    ((s['target'].numpy().transpose(1, 2, 0) + 1) * 127.5).astype(np.uint8),
                ], axis=1)
                rows.append(pair)
    if rows:
        canvas = np.concatenate(rows, axis=0)
        out = 'image_pair_check.png'
        PILImage.fromarray(canvas).save(out)
        print(f'saved: {out}')