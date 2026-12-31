# util/image_plots.py
"""
真实数据可视化：2D 配对图像（image2d）与 3D 体数据（image3d）。

image2d 每个存档轮次产出（vis_utils 的 image2d 分支消费）：
  epoch{XXXX}_compare.png   : 四列网格 cond | 1-step | N-step | target（8 行固定样本）
  epoch{XXXX}_evolution.png : 多步演化（8 行样本 x 6 个采样档；直桥/弯桥的直接证据）
  epoch{XXXX}_traj.png      : 轨迹 PCA 投影（fit 8 个 vis 样本 + 5 条线，低成本常规版）
仅最后一轮（epoch == cfg.max_epoch）追加：
  epoch{XXXX}_traj_full.png : 双云版 PCA 投影（fit 全量 vis 样本：cond 云 + target 云
                              + 5 条线）——观察跨域流动与回归塌缩的正式图，采样成本
                              只在训练结束付一次（3D 体数据同样安全）
可选（cfg.vis_draw_field=true 时追加）：
  epoch{XXXX}_field.png     : 位移场幅度 |D(z,t,x)| 热力图（诊断用；quiver 场图不画，
                              高维箭头图信噪比过低，幅度热力图已覆盖其诊断价值）
全部英文标注（服务器 matplotlib 中文字体不可靠）。

模型兼容性（纯数据消费，图函数不感知模型类型）：
  - BDF/回归   traj 起点 = cond（线从 cond 云内部出发）
  - RF/MF      traj 起点 = 噪声（线从云外插入；噪声云绘制待 RF/MF 移植时解决）
  - Drift/CM   traj = [起点, 终点] 两点的短线

待办（不在训练流程）：
  - DINOv2 特征空间版 PCA 轨迹图（语义/多样性镜头）：并入统一评估脚本 eval_BDF.py
    对 val/test 全量采样时计算（冻结 DINO 嵌入 + PCA；pixel 版是传输几何镜头，
    DINO 版是感知镜头，两张图各答各的问题）。
image3d：待实现（上 NCCT2CTA 时填充，见 run_image3d_visualization 注记）。
"""
import os
from os.path import join
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch


# ============================================================
# 全局绘图字体配置（统一维护处：改这里即可调整所有图的字号）
# ============================================================
FS_TITLE = 16      # 图标题
FS_LABEL = 16      # 轴标签（PC1 / PC2）
FS_TICK = 12       # 坐标刻度数字（-200 / -100 ...）
FS_LEGEND = 13     # 图例文字
FS_TEXT = 13       # 图内文字（演化图采样档标题、场图子标题等）
FS_SUPTITLE = 18   # figure 级总标题（场图等）


# ============================================================
# 工具：张量 -> 可视化网格
# ============================================================
def _to_uint8(img: torch.Tensor) -> np.ndarray:
    """(3, H, W) in [-1, 1] -> (H, W, 3) uint8"""
    return ((img.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()


def _save_grid(row_imgs_list, save_path, title=None):
    """
    rows : List[List[np.ndarray]]，每个内层 list 是一行图像（H, W, 3）uint8
    以白色缝隙拼接成网格，可选顶部标题（PIL 默认字体，字号不在上方 matplotlib 配置内）
    """
    n_rows = len(row_imgs_list)
    n_cols = len(row_imgs_list[0])
    h, w = row_imgs_list[0][0].shape[:2]
    gap = 4
    canvas = np.full((n_rows * h + gap * (n_rows - 1),
                      n_cols * w + gap * (n_cols - 1), 3), 255, np.uint8)
    for r, row in enumerate(row_imgs_list):
        for c, im in enumerate(row):
            canvas[r * (h + gap):r * (h + gap) + h,
                   c * (w + gap):c * (w + gap) + w] = im
    from PIL import Image, ImageDraw
    pil = Image.fromarray(canvas)
    if title:
        ImageDraw.Draw(pil).text((5, 2), title, fill=(255, 0, 0))
    pil.save(save_path)


# ============================================================
# image2d 入口（消费 sample(return_traj=True)，模型无关；图函数纯消费数据）
# ============================================================
def run_img2d_vis(model, batch, vis_dir, epoch, device, cfg,
                  n_show=8, n_traj=5):
    """
    Args:
        model : 须实现 sample(cond, sample_steps, return_traj) -> (samples, nfe, traj)
                单步模型（Drift/CM/回归）steps=1 同样适用（traj=[z0, z1]）
        batch : 一个验证 batch（'cond'/'target' 为 (B, 3, H, W) in [-1, 1]；
                train 脚本按 vis_samples_num 组装，常规图用前 8 个，双云版用全量）
        cfg   : 实验配置；可选 vis_draw_field（默认 False）启用位移场幅度诊断图
    """
    os.makedirs(vis_dir, exist_ok=True)
    cond_all = batch['cond'].to(device)                          # 全量（<=vis_samples_num）
    targ_all = batch['target'].to(device)
    cond, target = cond_all[:n_show], targ_all[:n_show]

    # ---- 采样：单步 + 多步（轨迹录制） ----
    f1, _ = model.sample(cond, sample_steps=1)
    n_steps = getattr(model, 'num_sample_steps', 20)
    fN, _, traj = model.sample(cond, sample_steps=n_steps, return_traj=True)
    if torch.is_tensor(traj) and traj.ndim == 5:   # (B, T, C, H, W) -> [T × (B, C, H, W)]
        traj = [t for t in traj.transpose(0, 1)]   # 下游 _plot_* 按帧列表消费；堆叠张量直接迭代会把 batch 维当帧（此前 Drift/CM 的 PCA 轨迹图因此画的是转置假图）

    # 1) 四列对比图
    rows = [[_to_uint8(cond[r]), _to_uint8(f1[r]), _to_uint8(fN[r]), _to_uint8(target[r])]
            for r in range(cond.size(0))]
    _save_grid(rows, join(vis_dir, f'epoch{epoch:04d}_compare.png'),
               title=f'cond | 1-step | {n_steps}-step | target | epoch {epoch}')

    # 2) 多步演化（采样档自适应；单步模型退化为 start/end 两列）
    _plot_step_evolution(traj, join(vis_dir, f'epoch{epoch:04d}_evolution.png'),
                         epoch=epoch, n_show=n_show)

    # 3) PCA 轨迹投影（常规版：fit 前 8 个样本，低成本）
    _plot_pca_traj(traj, cond, target,
                   join(vis_dir, f'epoch{epoch:04d}_traj.png'),
                   epoch=epoch, n_samples=n_traj, seed=0)

    # 3b) 双云版 PCA 轨迹：仅最后一轮（采样成本只付一次；3D 同样安全）
    if epoch == getattr(cfg, 'max_epoch', -1):
        _plot_pca_traj(traj, cond, target,
                       join(vis_dir, f'epoch{epoch:04d}_traj_full.png'),
                       epoch=epoch, n_samples=n_traj, seed=0,
                       cloud_cond=cond_all, cloud_target=targ_all)

    # 4) 位移场幅度诊断图（可选，cfg.vis_draw_field 启用）
    if getattr(cfg, 'vis_draw_field', False):
        _plot_field_magnitude(model, cond, traj,
                              join(vis_dir, f'epoch{epoch:04d}_field.png'),
                              epoch=epoch)


# ============================================================
# 多步演化：行 = 样本，列 = 采样档（直桥 vs 弯桥的直接证据）
# ============================================================
def _plot_step_evolution(traj, save_path, epoch=None, n_show=8, n_cols=6):
    """
    traj : [z_0, ..., z_n]，每个 (B, C, H, W)。列取 n_cols 个均匀采样档（含首尾）；
           单步模型（n=1）自然退化为 start | end 两列。
    """
    n = len(traj) - 1
    cols = sorted({round(i * n / max(n_cols - 1, 1)) for i in range(n_cols)})  # 含 0 和 n
    rows = []
    for r in range(min(n_show, traj[0].size(0))):
        rows.append([_to_uint8(traj[s][r]) for s in cols])
    _save_grid(rows, save_path,
               title=f'step: ' + ' | '.join(str(s) for s in cols) +
                     (f' | epoch {epoch}' if epoch is not None else ''))


# ============================================================
# PCA 轨迹追踪：高维图像轨迹 -> 2D 投影（传输几何镜头）
# ============================================================
def _plot_pca_traj(traj, cond, target, save_path, epoch=None, n_samples=5, seed=0,
                   cloud_cond=None, cloud_target=None):
    """
    做法：轨迹点 + cond + target（可选再加 cond/target 云）拉平后 fit 一次 PCA
          （前 2 主成分），逐样本画轨迹线——与 toy 轨迹图同构。
    注意：用 PCA 而非 t-SNE/UMAP（邻居关系不保持，轨迹线会骗人，且跨 epoch/跨模型
          不可比）；pixel 空间低维成分通常对应亮度/低频（域间隙）方向，路径形态
          （直/弯、终点与真值的相对位置）可读，但 PC 轴数值无物理含义，且
          纹理等细尺度多样性不在此镜头内（DINO 特征版在 eval_BDF.py 中另绘）。
    cloud_cond / cloud_target : 双云版（traj_full.png）传入，各绘制成分布云背景；
          常规版不传，仅绘制参与 fit 的少量 target 点。
    图例约定：圆 = start（轨迹起点），方块 = end/pred（轨迹终点），
              星 = target（配对真值）；线/标记颜色仅区分样本，无语义。
    d 数值不入图（重叠不可读），统一打在日志（[TrajPCA] sample | ...）。
    """
    T = torch.stack([t.flatten(1).cpu() for t in traj], dim=0)   # (n+1, B, D)
    X = cond.flatten(1).cpu()
    Y = target.flatten(1).cpu()
    n_steps = T.shape[0] - 1

    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    fit_pts = [T.reshape(-1, T.shape[-1]), X, Y]
    if cloud_cond is not None:
        fit_pts.append(cloud_cond.flatten(1).cpu())
    if cloud_target is not None:
        fit_pts.append(cloud_target.flatten(1).cpu())
    pca.fit(torch.cat(fit_pts, dim=0).numpy())
    T2 = pca.transform(T.reshape(-1, T.shape[-1]).numpy())      # 先摊平成 2D 再投影
    T2 = T2.reshape(T.shape[0], T.shape[1], 2)                   # (n+1, B, 2)
    X2 = pca.transform(X.numpy())
    Y2 = pca.transform(Y.numpy())

    _COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    rng = np.random.RandomState(seed)
    idx = rng.choice(T.shape[1], min(n_samples, T.shape[1]), replace=False)

    fig, ax = plt.subplots(figsize=(8, 7))
    handles = []
    if cloud_target is not None:                                 # 双云版背景
        Yc2 = pca.transform(cloud_target.flatten(1).cpu().numpy())
        ax.scatter(Yc2[:, 0], Yc2[:, 1], c='#7fc97f', s=12, alpha=0.3)
        handles.append(Line2D([0], [0], marker='.', color='none',
                              markerfacecolor='#7fc97f', markersize=12, alpha=0.5,
                              label='target cloud'))
    if cloud_cond is not None:
        Xc2 = pca.transform(cloud_cond.flatten(1).cpu().numpy())
        ax.scatter(Xc2[:, 0], Xc2[:, 1], c='#9aa5b1', s=12, alpha=0.3)
        handles.append(Line2D([0], [0], marker='.', color='none',
                              markerfacecolor='#9aa5b1', markersize=12, alpha=0.5,
                              label='cond cloud'))
    if cloud_target is None:                                     # 常规版：少量 target 点
        ax.scatter(Y2[:, 0], Y2[:, 1], c='#7fc97f', s=8, alpha=0.3)
        handles.append(Line2D([0], [0], marker='.', color='none',
                              markerfacecolor='#7fc97f', markersize=10, alpha=0.5,
                              label='target'))

    rows = []
    for i, k in enumerate(idx):
        P = T2[:, k, :]
        dist = float(np.linalg.norm(P[-1] - Y2[k]))
        rows.append((i + 1, k, dist))
        c = _COLORS[i % 5]
        ax.plot(P[:, 0], P[:, 1], 'o-', ms=3, lw=1.2, color=c, alpha=0.75)
        ax.scatter(*P[0], marker='o', s=90, c=c, edgecolors='k', zorder=5)
        ax.scatter(*P[-1], marker='s', s=90, c=c, edgecolors='k', zorder=5)
        ax.scatter(*Y2[k], marker='*', s=200, c=c, edgecolors='k', zorder=6)

    # 形状语义图例（不上颜色）：圆=start，方块=end/pred，星=target
    handles.extend([
        Line2D([0], [0], marker='o', color='none', markerfacecolor='lightgray',
               markeredgecolor='k', markersize=10, label='start'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='lightgray',
               markeredgecolor='k', markersize=10, label='end (pred)'),
        Line2D([0], [0], marker='*', color='none', markerfacecolor='lightgray',
               markeredgecolor='k', markersize=14, label='target (paired)'),
    ])
    # d 数值：图内不打标注，PC1 轴下方色条 + 数值图例行（按样本着色）
    d_handles = [Line2D([0], [0], color=_COLORS[j % 5], lw=3,
                        label=f'#{sid} d={d:.4f}') for j, (sid, _, d) in enumerate(rows)]
    lim = np.abs(np.concatenate([T2.reshape(-1, 2), Y2, X2])).max() * 1.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=FS_TICK)
    ax.set_xlabel('PC1', fontsize=FS_LABEL)
    ax.set_ylabel('PC2', fontsize=FS_LABEL)
    ax.set_title(f'Trajectory PCA proj. ({n_steps} steps, pixel space)' +
                 (f' | epoch {epoch}' if epoch is not None else ''),
                 fontsize=FS_TITLE)
    ax.legend(handles=handles, fontsize=FS_LEGEND, loc='upper right')
    ax.legend(handles=d_handles, fontsize=FS_LEGEND, loc='upper center',
              bbox_to_anchor=(0.5, -0.12), ncol=min(4, len(d_handles)),
              frameon=False)                                     # d 色条：PC1 轴下方
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()

    # d 数值不打在图内（重叠不可读），打在日志（图下方控制台/training.txt）
    # header = f'[TrajPCA epoch={epoch}] ' if epoch is not None else '[TrajPCA] '
    # logging.info(header + 'sample | end-to-target PCA dist')
    # for sid, k, d in rows:
    #     logging.info(f'  #{sid} (batch idx {k}): d={d:.3f}')


# ============================================================
# 位移场幅度诊断（可选）：|D(z, t, x)| 逐像素热力图，t 从轨迹快照取
# ============================================================
def _plot_field_magnitude(model, cond, traj, save_path, epoch=None,
                          t_list=(0.0, 0.25, 0.5, 0.75, 1.0)):
    """
    以第 1 个 cond 样本为参考 x，z 取轨迹对应步的 z_k（t = k/n），
    画 |D| 的逐像素幅度热力图。t=1 处应接近零（边界条件），整体应随 t 衰减；
    若出现高幅度异常区域或 t=1 不衰减，提示训练病态。
    （quiver 场图不画：高维箭头图信噪比过低，幅度图已覆盖诊断需求。）
    """
    n = len(traj) - 1
    x = cond[:1]                                                 # 参考条件 (1, C, H, W)
    fig, axes = plt.subplots(1, len(t_list), figsize=(4 * len(t_list), 4.4))
    for ax, t_val in zip(axes, t_list):
        k = min(round(t_val * n), n)
        z = traj[k][:1]                                           # 该步快照作为 z
        tt = torch.full((1, 1), k / n, device=z.device)
        with torch.no_grad():
            d = model.model(z, tt, x)                            # (1, C, H, W) 位移场
        mag = d[0].pow(2).sum(0).sqrt().cpu().numpy()            # (H, W) 逐像素 |D|
        im = ax.imshow(mag, cmap='viridis')
        ax.set_title(f't={k / n:.2f} | mean|D|={mag.mean():.3f}', fontsize=FS_TEXT)
        ax.axis('off')
        plt.colorbar(im, ax=ax, label='|D|', fraction=0.046)
    fig.suptitle(f'Displacement magnitude |D(z,t,x)|' +
                 (f' | epoch {epoch}' if epoch is not None else ''),
                 fontsize=FS_TITLE)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


# ============================================================
# image3d：待实现（NCCT2CTA 时填充）
# ============================================================
def run_image3d_visualization(model, batch, vis_dir, epoch, device, cfg):
    raise NotImplementedError(
        'image3d 可视化待实现：移植 train_RectifiedFlow_DeEq.py 的 visualize_sample，'
        '输入 batch[\'cond\']/batch[\'target\'] 为体数据，model.sample 生成 fake。')