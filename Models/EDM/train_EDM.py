# Models/EDM/train_EDM.py
"""
EDM 条件生成基线训练脚本（结构对照 Models/CM/train_CM.py，同骨架换模型）。
数据 / 优化器 / EMA / 周期线 / 日志口径与其余基线完全一致，保证公平对比。
实现忠实官方 NVlabs/edm（Karras 预条件化 + lognormal 训练分布 + Heun/churn 采样器，
逐行对应见 Models/EDM/EDM.py docstring）。
注意：EDM 是多步质量锚点；1-NFE 单次去噪、Heun N 步 = 2N−1 次网络求值（NFE 如实返回）。
默认 S_churn=0（确定性采样）；churn 参数需按数据调（论文 Appendix E.2 网格搜索），
配置里保留 S_churn/S_tmin/S_tmax/S_noise 供对照跑。
训练侧监控：total（EDM 加权去噪损失）与 sigma_mean（训练噪声水平抽样均值）。
"""
import os, sys, argparse, setproctitle, logging
from os.path import join

# NPU环境设置
os.environ['ASCEND_SLOG_PRINT_TO_STDOUT'] = '0'
os.environ['ASCEND_GLOBAL_LOG_LEVEL'] = '3'
os.environ['ASCEND_LOG_DEVICE_FLUSH_TIMEOUT'] = '0'
cann_python_path = '/home/HwHiAiUser/Ascend/ascend-toolkit/8.2.RC1/python/site-packages'
os.environ['PYTHONPATH'] = cann_python_path + (':' + os.environ['PYTHONPATH'] if 'PYTHONPATH' in os.environ else '')
sys.path.insert(0, cann_python_path)
os.environ['ASCEND_LAUNCH_BLOCKING'] = '0'
os.environ['NPU_FUZZY_COMPILE'] = '0'
os.environ['ASCEND_PRECISION_MODE'] = 'must_keep_origin_dtype'

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, PROJECT_ROOT)
from util.train_utils import (load_config, save_config, EpochCSVLogger, CkptManager,
                              get_device, setup_seed, logger_setup)
from util.build_utils import build_net, build_dataset, build_optimizer
from util.vis_utils import run_visualization       # 可视化分发层（vis_type 驱动）
from util.val_utils import MetricsManager          # 统一验证指标管理器：MAE/MSE/RMSE/PSNR/SSIM/LPIPS 跨 batch 累加
from util.augment import build_augment_pipe          # [增广] 框架级增广管理：数据集出干净数据，增广由 AugmentPipe 训练期接管
from Models.EDM.EDM import EDM
from ema_pytorch import EMA


@torch.no_grad()
def eval_sampling(model, dl, dev, steps):
    """采样配对 MSE + 终点平均 L2 距离：与其余基线同口径（EDM 每步重抽 churn 噪声）。
    另输出统一验证指标 {mae,mse,rmse,psnr,ssim,lpips}_{nfe}（util/val_utils 的 MetricsManager，逐样本加权平均）。"""
    res = {}
    for nfe in steps:
        se, de, cnt = 0.0, 0.0, 0
        mgr = MetricsManager()                              # 统一验证指标：MAE/MSE/RMSE/PSNR/SSIM/LPIPS
        for batch in dl:
            x = batch['cond'].to(dev)
            y = batch['target'].to(dev)
            pred, _ = model.sample(x, sample_steps=nfe)
            se += F.mse_loss(pred, y, reduction='sum').item()
            de += torch.norm(pred - y, dim=1).sum().item()
            cnt += y.size(0)
            mgr.update(pred, y)                             # 逐样本加权累加
        res[f'nfe_{nfe}'] = se / cnt
        res[f'nfe_{nfe}_dist'] = de / cnt
        for k, v in mgr.compute().items():
            res[f'{k}_{nfe}'] = v                           # 新增列：{mae,mse,rmse,psnr,ssim,lpips}_{nfe}
    return res


def main():
    parser = argparse.ArgumentParser()
    setproctitle.setproctitle('lkx EDM 12/25')
    parser.add_argument('--cfg', type=str,
        # default='/home/longkaixing/FastGen/config/EDM/261221_EDM_facades.yaml')
        default='/home/longkaixing/FastGen/config/EDM/261224_EDM_facades.yaml')
    args_cli = parser.parse_args()
    args = load_config(args_cli.cfg)

    device = get_device(args.device)
    setup_seed(args.seed)

    # ---- 产物目录 + 配置副本 + 日志 ----
    save_path = join(PROJECT_ROOT, args.save_dir, args.save_name)
    os.makedirs(save_path, exist_ok=True)
    logger_setup(save_path, 'training')
    save_config(args_cli.cfg, save_path, args.save_name)
    logging.info(f'配置已加载: {args_cli.cfg} | save_name={args.save_name}')

    csv_writer = EpochCSVLogger(save_path, f'{args.save_name}.csv', resume=args.resume)
    ckpt_manager = CkptManager(join(save_path, 'ckpt'), save_freq=args.save_ckpt_every)

    # ---- 数据 / 模型 / 优化器 ----
    train_set = build_dataset(args, 'train')
    val_set = build_dataset(args, 'val')
    data_gen = torch.Generator().manual_seed(args.seed)  # 数据流随机种子
    train_dl = DataLoader(train_set, batch_size=args.bs, shuffle=True, generator=data_gen)
    val_dl = DataLoader(val_set, batch_size=getattr(args, 'val_bs', args.bs), shuffle=False)

    ec = args.edm_config
    # [增广] 官方 AugmentPipe：yaml 配置块存在即启用；数据集永远干净，增广仅在训练期生效
    augment_pipe = build_augment_pipe(args)
    edm = EDM(build_net(args), num_sample_steps=args.num_sample_steps,
              edm_config=ec, augment_pipe=augment_pipe).to(device)
    opt = build_optimizer(args, edm.net.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.max_epoch, eta_min=args.lr * 0.01)
    ema = EMA(edm, beta=0.95, update_every=args.ema_update_every)

    logging.info(f'数据集: train={len(train_set)} val={len(val_set)} | '
                 f'模型={args.model_name} | solver={ec.solver} S_churn={ec.S_churn} '
                 f'σ=[{ec.sigma_min},{ec.sigma_max}] ρ={ec.rho} | '
                 f'lr={args.lr} bs={args.bs} max_epoch={args.max_epoch} | '
                 f'增广={"AugmentPipe label_dim=" + str(augment_pipe.label_dim) if augment_pipe else "无"}')
    # ---- 断点恢复 ----
    start_epoch, global_steps = 1, 1
    if args.resume:
        ckpt = ckpt_manager.load_last(k=1, map_location=device)
        if ckpt is not None:
            start_epoch, global_steps, _ = ckpt_manager.resume_from_ckpt(ckpt, edm, opt, scheduler)
            ema.ema_model.load_state_dict(ckpt['ema_state_dict'])  # EMA 权重同步恢复

    # ---- 训练循环 ----
    for epoch in range(start_epoch, args.max_epoch + 1):
        edm.train()
        agg = {}
        for batch in tqdm(train_dl, desc=f'Epoch {epoch}/{args.max_epoch}', ncols=100):
            x = batch['cond'].to(device)  # (y[0].detach().cpu() * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy() 可视化
            y = batch['target'].to(device)
            loss, loss_dict = edm(x, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(edm.net.parameters(), max_norm=1.0)  # 梯度裁剪
            opt.step()
            ema.update()
            global_steps += 1
            for k, v in loss_dict.items():
                agg[k] = agg.get(k, 0.0) + v
        scheduler.step()
        train_avg = {k: v / len(train_dl) for k, v in agg.items()}

        edm.eval()
        val_total, val_cnt = 0.0, 0
        if epoch % args.val_every == 0 or epoch == args.max_epoch:
            with torch.no_grad():
                for batch in val_dl:
                    x = batch['cond'].to(device)
                    y = batch['target'].to(device)
                    _, ld = edm(x, y)
                    val_total += ld['total'] * x.size(0)
                    val_cnt += x.size(0)
            val_total /= max(val_cnt, 1)

        mse_res = eval_sampling(ema.ema_model, val_dl, device, args.eval_steps) \
            if epoch % args.eval_every == 0 or epoch == args.max_epoch else {}

        # 可视化（经 vis_utils 分发：image2d 对比图 + 演化 + PCA 轨迹）
        if epoch % args.vis_every == 0 or epoch == args.max_epoch:
            os.makedirs(join(save_path, 'output_images'), exist_ok=True)
            xs, ys, n = [], [], 0
            for b in val_dl:
                xs.append(b['cond'])
                ys.append(b['target'])
                n += b['cond'].size(0)
                if n >= args.vis_samples_num:
                    break
            batch_vis = {'cond': torch.cat(xs), 'target': torch.cat(ys)}
            run_visualization(args, ema.ema_model, batch_vis,
                              join(save_path, 'output_images'), epoch, device)

        # ---- 日志 / 存档 / epoch 收尾 ----
        log_dict = {'train_total': train_avg['total'], 'val_total': val_total}
        log_dict.update({f'train_{k}': v for k, v in train_avg.items() if k != 'total'})
        log_dict.update(mse_res)
        csv_writer.add_epoch(epoch, **log_dict)
        ckpt_manager.save_epoch(epoch, 1, edm, opt, scheduler=scheduler,
                                global_steps=global_steps,
                                extra={'ema_state_dict': ema.ema_model.state_dict()})
        train_set.on_epoch_end()
        val_set.on_epoch_end()

        logging.info(f"[{epoch:4d}] total={train_avg['total']:.4f} val={val_total:.4f} | "
              + " ".join(f"{k}={v:.4f}" for k, v in train_avg.items() if k != 'total')
              + (" | " + " ".join(f"{k}={v:.3f}" for k, v in mse_res.items()) if mse_res else ""))

    logging.info(f'训练完成，产物在 {save_path}')


if __name__ == '__main__':
    main()