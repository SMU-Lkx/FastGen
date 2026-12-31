# util/sample_utils.py — 采样评估公共组件（eval_EDM / eval_BDF 等评估脚本共用）
#
# 统一约定（对所有模型通用）：
#   指标列 = sample + METRIC_FNS 全部键（mae/mse/rmse/psnr/ssim/lpips/gmsd/brisque/niqe，
#            注册表唯一来源在 util/val_utils.py，此处直接引用不复制）
#   对比图 = N 行×3 列（cond | sample | target），每 grid_rows 例一张，超参见调用方

import torch
import pandas as pd
from torchvision.utils import save_image
from tqdm import tqdm

from util.train_utils import setup_seed
from util.val_utils import METRIC_FNS  # 指标注册表唯一来源：val_utils


@torch.no_grad()
def sample_and_eval(dl, dev, img_dir, sample_fn, seed=1234, grid_rows=20, save_mode='grid'):
    """逐样本（B=1）采样并计算全指标，同时存对比图。

    sample_fn(cond) -> pred：模型相关的采样逻辑由调用方封装
    （步数/churn/权重加载等都在外层设置好，本函数只负责遍历-采样-算指标-存图）。
    save_mode = 'grid'   : 每 grid_rows 例拼一张 N 行×3 列大图，命名 cat_{起始}-{终止}.png（三位序号，如 cat_000-019.png）
    save_mode = 'single' : 每个配对样本单独一张（1 行×3 列 cond|sample|target），命名 sample_{序号}.png（三位，如 sample_000.png）
    返回 {sample_idx: {metric: value}}。
    """
    assert save_mode in ('grid', 'single'), f"save_mode 仅支持 'grid' / 'single'，得到 {save_mode}"
    setup_seed(seed)  # 固定噪声种子，多次运行可比
    records = {}      # sample_idx -> {metric: value}
    rows = []         # 当前拼图累积的行 [(cond, sample, target), ...]
    start = 0         # 当前拼图的首个样本序号
    n_total = len(dl.dataset)
    for i, batch in enumerate(tqdm(dl, desc='采样评估', ncols=100)):
        cond = batch['cond'].to(dev)
        target = batch['target'].to(dev)
        pred = sample_fn(cond)
        records[i] = {name: fn(pred, target) for name, fn in METRIC_FNS.items()}
        rows.append((cond.cpu(), pred.cpu(), target.cpu()))
        if save_mode == 'single':
            save_compare_grid(rows, img_dir / f'sample_{i:03d}.png')
            rows = []
        elif len(rows) == grid_rows or i == n_total - 1:
            save_compare_grid(rows, img_dir / f'cat_{start:03d}-{i:03d}.png')
            rows, start = [], i + 1
    return records


def save_compare_grid(rows, path, nrow=3):
    """rows: [(cond, sample, target), ...]，拼成 N 行×nrow 列（范围 [-1,1] 直接保存）。"""
    tensors = []
    for tup in rows:
        tensors += list(tup)
    grid = torch.cat(tensors, dim=0)
    save_image(grid, str(path), nrow=nrow, normalize=True, value_range=(-1, 1))


def save_metrics_csv(records, csv_path):
    """每行一例样本，列 = sample + METRIC_FNS 键序；表尾追加 mean/std 两行（save_records 风格）。"""
    cols = ['sample'] + list(METRIC_FNS)
    df = pd.DataFrame([{'sample': i, **records[i]} for i in range(len(records))], columns=cols)
    df.to_csv(csv_path, index=False)
    summary = pd.DataFrame(
        {'sample': ['mean', 'std']}
        | {c: [df[c].mean(), df[c].std()] for c in cols if c != 'sample'})
    summary.to_csv(csv_path, index=False, mode='a', header=False)