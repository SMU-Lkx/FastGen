# util/toy_plots.py
"""
toy 点分布可视化（train 脚本经 vis_utils.run_visualization 按 vis_type 分发到这里）。
全部英文标注（服务器 matplotlib 中文字体不可靠，与真实数据可视化习惯一致）。
所有图统一坐标范围（从参与绘制的全部数据自动计算最大绝对值 + 边距），
保证同一张图的各子图形状可比，避免坐标框自动缩放伪造运动/差异。

设计（两层，模型无关）：
  - 单步模型：run_1step_visualization，三格对比图（source | 1-step | target）；
  - 多步模型：run_multistep_visualization，四格对比 + 演化 + 逐样本轨迹，
    轨迹一律由 model.sample(..., return_traj=True) 录制（list: [z_0..z_n]），
    图函数纯消费数据，不触碰模型内部（步进语义差异封装在各自 sample 里）；
  - BDF 专属第四张（位移场诊断）只在 run_toy_visualization 中保留。
"""
import os, logging
from os.path import join
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

_TARGET_BG = dict(c='#7fc97f', s=3, alpha=0.15)   # 目标分布淡背景
_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']


def _unified_lim(*arrays):
    """从全部参与绘制的数据中计算统一坐标半宽（最大绝对值 + 边距）"""
    return np.abs(np.concatenate(arrays)).max() + 0.5


# ---------- 0a. 单步模型入口 ----------
def run_1step_visualization(model, x, y, vis_dir, epoch, device, model_name='model'):
    """单步生成模型：sample(1) + 三格对比图。回归 / GAN 等无轨迹模型走此入口。"""
    x = x.to(device)
    y = y.to(device)
    pred, _ = model.sample(x, sample_steps=1)
    plot_1step_comparison(x.cpu().numpy(), y.cpu().numpy(), pred.cpu().numpy(),
                          join(vis_dir, f'epoch{epoch:04d}_compare.png'),
                          epoch, model_name=model_name)


# ---------- 0b. 多步模型入口 ----------
def run_multistep_visualization(model, x, y, vis_dir, epoch, device, model_name='model'):
    """多步生成模型：四格对比（1-step vs N-step）+ 演化 + 逐样本轨迹。
    轨迹由 sample(return_traj=True) 录制；步进语义（比例步长 / 均匀 Euler / DDPM ancestral...）
    由各自封装类的 sample 内部决定，本层不感知。"""
    x = x.to(device)
    y = y.to(device)
    f1, _ = model.sample(x, sample_steps=1)
    fN, _, traj = model.sample(x, sample_steps=model.num_sample_steps, return_traj=True)
    plot_transform_comparison(x.cpu().numpy(), y.cpu().numpy(),
                            f1.cpu().numpy(), fN.cpu().numpy(),
                            join(vis_dir, f'epoch{epoch:04d}_compare.png'),
                            epoch, model.num_sample_steps, model_name=model_name)
    plot_stepwise_evolution(traj, y, join(vis_dir, f'epoch{epoch:04d}_evolution.png'))
    plot_trajectories(traj, y, join(vis_dir, f'epoch{epoch:04d}_traj.png'), epoch=epoch)


# ---------- 0c. BDF 四图全套入口（含位移场诊断，BDF 专属第四张） ----------
def run_toy_visualization(model, x, y, vis_dir, epoch, device):
    """BDF 实验全套可视化：对比图 + 演化 + 轨迹 + 位移场（每个存档轮次四张）"""
    x = x.to(device)
    y = y.to(device)
    f1, _ = model.sample(x, sample_steps=1)
    fm, _, traj = model.sample(x, sample_steps=model.num_sample_steps, return_traj=True)
    plot_transform_comparison(x.cpu().numpy(), y.cpu().numpy(),
                              f1.cpu().numpy(), fm.cpu().numpy(),
                              join(vis_dir, f'epoch{epoch:04d}_compare.png'),
                              epoch, model.num_sample_steps)
    plot_stepwise_evolution(traj, y, join(vis_dir, f'epoch{epoch:04d}_evolution.png'))
    plot_trajectories(traj, y, join(vis_dir, f'epoch{epoch:04d}_traj.png'),
                      epoch=epoch)
    plot_displacement_field(model, x[0:1],
                            join(vis_dir, f'epoch{epoch:04d}_field.png'))


# ---------- 1. 主对比图：source | 1-step | N-step | target ----------
def plot_transform_comparison(x, y, f_single, f_multi, save_path, epoch, n_steps, model_name='BDF'):
    lim = _unified_lim(x, y, f_single, f_multi)
    cols = [('source (x)', x, '#9aa5b1'),
            (f'{model_name} 1-step', f_single, '#d62728'),
            (f'{model_name} {n_steps}-step', f_multi, '#9467bd'),
            ('target (y)', y, '#2ca02c')]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (name, pts, c) in zip(axes, cols):
        ax.scatter(pts[:, 0], pts[:, 1], s=6, c=c, alpha=0.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(name)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
    fig.suptitle(f'Epoch {epoch}')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


# ---------- 1b. 单步生成模型对比图：source | model(1-step) | target ----------
def plot_1step_comparison(x, y, pred, save_path, epoch, model_name='model'):
    """单步生成模型的对比图：无中间生成轨迹的模型共用此口径
    （回归 / GAN / 单步蒸馏）。坐标口径与上方四格对比图一致。"""
    lim = _unified_lim(x, y, pred)
    cols = [('source (x)', x, '#9aa5b1'),
            (f'{model_name} (1-step)', pred, '#d62728'),
            ('target (y)', y, '#2ca02c')]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (name, pts, c) in zip(axes, cols):
        ax.scatter(pts[:, 0], pts[:, 1], s=6, c=c, alpha=0.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(name)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
    fig.suptitle(f'Epoch {epoch}')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


# ---------- 2. 逐步演化：中间快照（纯数据：消费录制轨迹 traj = [z_0..z_n]） ----------
def plot_stepwise_evolution(traj, y, save_path, show_steps=(0, 3, 6, 9, 12, 15, 20)):
    n = len(traj) - 1
    cols = sorted({round(s * n / max(show_steps)) for s in show_steps})  # 展示档随实际步数自适应
    lim = _unified_lim(*[t.detach().cpu().numpy() for t in traj], y.detach().cpu().numpy())
    y_np = y.cpu().numpy()
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 4.4))
    for ax, s in zip(axes, cols):
        pts = traj[s].cpu().numpy()
        ax.scatter(y_np[:, 0], y_np[:, 1], **_TARGET_BG)
        ax.scatter(pts[:, 0], pts[:, 1], s=5, c='#1f77b4', alpha=0.45)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(f'step {s}/{n}')
        ax.set_aspect('equal')
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


# ---------- 3. 逐样本轨迹：路径 + 配对目标星标 + 坐标数值（纯数据） ----------
def plot_trajectories(traj, y, save_path, n_samples=5, seed=0, epoch=None):
    from matplotlib.lines import Line2D
    T = np.stack([t.detach().cpu().numpy() for t in traj], axis=0)   # (n+1, B, 2)
    n_steps = T.shape[0] - 1
    idx = np.random.RandomState(seed).choice(T.shape[1], n_samples, replace=False)
    y_np = y.detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(y_np[:, 0], y_np[:, 1], label='target', **_TARGET_BG)
    rows = []                          # (sample_id, start, end, target, dist)
    for i, k in enumerate(idx):
        P = T[:, k, :]
        dist = float(np.linalg.norm(P[-1] - y_np[k]))
        rows.append((i + 1, P[0].copy(), P[-1].copy(), y_np[k].copy(), dist))
        ax.plot(P[:, 0], P[:, 1], 'o-', ms=3, lw=1.2, color=_COLORS[i], alpha=0.7)
        ax.scatter(*P[0], marker='o', s=90, c=_COLORS[i], edgecolors='k', zorder=5)
        ax.scatter(*P[-1], marker='s', s=90, c=_COLORS[i], edgecolors='k', zorder=5)
        ax.scatter(y_np[k, 0], y_np[k, 1], marker='*', s=200, c=_COLORS[i],
                   edgecolors='k', zorder=6, label=f'sample {i+1}')
        ax.annotate(f'd={dist:.2f}', xy=P[-1], xytext=(7, 7),
                    textcoords='offset points', fontsize=8, color=_COLORS[i])
    lim = _unified_lim(y_np, T.reshape(-1, 2))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.set_title(f'Trajectories ({n_steps} steps)')

    shape_handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor='lightgray',
               markeredgecolor='k', markersize=10, label='start'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='lightgray',
               markeredgecolor='k', markersize=10, label='end'),
        Line2D([0], [0], marker='*', color='none', markerfacecolor='lightgray',
               markeredgecolor='k', markersize=14, label='paired target'),
    ]
    sample_handles, sample_labels = ax.get_legend_handles_labels()
    ax.legend(handles=shape_handles + sample_handles,
              labels=[h.get_label() for h in shape_handles] + sample_labels,
              fontsize=8, loc='upper right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()

    # 坐标数值表：终端 + training.txt 双通道，供精确核对到达情况
    header = f'[Traj epoch={epoch}] ' if epoch is not None else '[Traj] '
    logging.info(header + 'sample | start | end(pred) | target | dist')
    for sid, s, e, t, d in rows:
        logging.info(f'  #{sid}: start=({s[0]:+.2f},{s[1]:+.2f}) '
                     f'end=({e[0]:+.2f},{e[1]:+.2f}) '
                     f'target=({t[0]:+.2f},{t[1]:+.2f}) dist={d:.3f}')


# ---------- 4. 位移场诊断：quiver + 幅度云图（BDF 专属，消费 model.model） ----------
def plot_displacement_field(model, x_ref, save_path, t=0.5, half_range=4.0, n_grid=30):
    xs = torch.linspace(-half_range, half_range, n_grid)
    gx, gy = torch.meshgrid(xs, xs, indexing='xy')
    grid = torch.stack([gx, gy], -1).reshape(-1, 2).to(x_ref.device)
    tt = torch.full((grid.size(0), 1), t, device=x_ref.device)
    xr = x_ref[:1].repeat(grid.size(0), 1)
    with torch.no_grad():
        d = model.model(grid, tt, xr).cpu().numpy()
    grid_np = grid.cpu().numpy()
    ref = x_ref[:1].cpu().numpy()[0]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sk = 2
    axes[0].quiver(grid_np[::sk, 0], grid_np[::sk, 1], d[::sk, 0], d[::sk, 1], alpha=0.5)
    axes[0].scatter(ref[0], ref[1], marker='*', s=300, c='r', label='source x', zorder=5)
    axes[0].set_title(f'Displacement field D(z, t={t}, x=fixed)')
    axes[0].set_aspect('equal')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    norm = np.linalg.norm(d, axis=1).reshape(n_grid, n_grid)
    im = axes[1].contourf(gx.cpu().numpy(), gy.cpu().numpy(), norm, levels=20, cmap='viridis')
    axes[1].scatter(ref[0], ref[1], marker='*', s=300, c='r', zorder=5)
    axes[1].set_title('|D| magnitude')
    axes[1].set_aspect('equal')
    for a in axes:
        a.set_xlim(-half_range, half_range)
        a.set_ylim(-half_range, half_range)
    plt.colorbar(im, ax=axes[1], label='|D|')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()