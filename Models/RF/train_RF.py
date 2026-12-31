# Models/RF/train_RF.py
"""
RectifiedFlow 条件生成基线 toy 训练脚本（结构对照 Models/RegGen/train_RegGen.py，同骨架换模型）。
数据 / 优化器 / EMA / 周期线 / 日志口径与 BDF 完全一致，保证公平对比。
注意：RF 从噪声出发、cond 全程作条件（生成式 p(y|x)），nfe 小档位差是其方法本貌。
可视化经 vis_utils 分发（toy_multistep：四格对比 + 演化 + 轨迹，trajectory 由 sample 录制）。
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
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, PROJECT_ROOT)
from util.train_utils import (load_config, save_config, EpochCSVLogger, CkptManager,
                              get_device, setup_seed, logger_setup)
from util.build_utils import build_net, build_dataset, build_optimizer
from util.vis_utils import run_visualization       # 可视化分发层（vis_type 驱动）
from Models.RF.RectifiedFlow import RectifiedFlow
from ema_pytorch import EMA


@torch.no_grad()
def eval_sampling(model, dl, dev, steps):
    """采样配对 MSE + 终点平均 L2 距离：与 train_BDF.eval_sampling 同口径。
    RF 从噪声出发每次采样重抽噪声（生成式 p(y|x) 评估）；
    （nfe_* = 每点两坐标平方和，约为逐坐标 MSE 的两倍，各模型一致可比）"""
    res = {}
    for nfe in steps:
        se, de, cnt = 0.0, 0.0, 0
        for batch in dl:
            x = batch['cond'].to(dev)
            y = batch['target'].to(dev)
            pred, _ = model.sample(x, sample_steps=nfe)
            se += F.mse_loss(pred, y, reduction='sum').item()
            de += torch.norm(pred - y, dim=1).sum().item()
            cnt += y.size(0)
        res[f'nfe_{nfe}'] = se / cnt
        res[f'nfe_{nfe}_dist'] = de / cnt
    return res


def main():
    parser = argparse.ArgumentParser()
    setproctitle.setproctitle('lkx RF 12/19')
    parser.add_argument('--cfg', type=str,
        default='/home/longkaixing/FastGen/config/RF/261217_RF_toy.yaml')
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
    train_dl = torch.utils.data.DataLoader(train_set, batch_size=args.bs, shuffle=True, generator=data_gen)
    val_dl = torch.utils.data.DataLoader(val_set, batch_size=getattr(args, 'val_bs', args.bs), shuffle=False)

    nc = args.noise_config
    rf = RectifiedFlow(build_net(args), num_sample_steps=args.num_sample_steps,
                       eps=nc.eps, noise_scale=nc.noise_scale, init_type=nc.init_type,
                       clip_range=tuple(nc.clip_range) if nc.clip_range is not None else None,
                       sigma_variance=nc.sigma_variance).to(device)
    opt = build_optimizer(args, rf.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.max_epoch, eta_min=args.lr * 0.01)
    ema = EMA(rf, beta=0.95, update_every=args.ema_update_every)

    logging.info(f'数据集: train={len(train_set)} val={len(val_set)} | '
                 f'模型={args.model_name} hidden={args.hidden_dim}x{args.n_layers} | '
                 f'起点=噪声({nc.init_type}) eps={nc.eps} | '
                 f'lr={args.lr} bs={args.bs} max_epoch={args.max_epoch}')
    # ---- 断点恢复 ----
    start_epoch, global_steps = 1, 1
    if args.resume:
        ckpt = ckpt_manager.load_last(k=1, map_location=device)
        if ckpt is not None:
            start_epoch, global_steps, _ = ckpt_manager.resume_from_ckpt(ckpt, rf, opt, scheduler)
            ema.ema_model.load_state_dict(ckpt['ema_state_dict'])  # EMA 权重同步恢复

    # ---- 训练循环 ----
    for epoch in range(start_epoch, args.max_epoch + 1):
        rf.train()
        agg = {}
        for batch in tqdm(train_dl, desc=f'Epoch {epoch}/{args.max_epoch}', ncols=100):
            x = batch['cond'].to(device)
            y = batch['target'].to(device)
            loss, loss_dict = rf(x, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rf.parameters(), max_norm=1.0)  # 梯度裁剪
            opt.step()
            ema.update()
            global_steps += 1
            for k, v in loss_dict.items():
                agg[k] = agg.get(k, 0.0) + v
        scheduler.step()
        train_avg = {k: v / len(train_dl) for k, v in agg.items()}

        rf.eval()
        val_total, val_cnt = 0.0, 0
        if epoch % args.val_every == 0 or epoch == args.max_epoch:
            with torch.no_grad():
                for batch in val_dl:
                    x = batch['cond'].to(device)
                    y = batch['target'].to(device)
                    _, ld = rf(x, y)
                    val_total += ld['total'] * x.size(0)
                    val_cnt += x.size(0)
            val_total /= max(val_cnt, 1)

        mse_res = eval_sampling(ema.ema_model, val_dl, device, args.eval_steps) \
            if epoch % args.eval_every == 0 or epoch == args.max_epoch else {}

        # 可视化（经 vis_utils 分发：toy_multistep = 四格对比 + 演化 + 轨迹）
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
        ckpt_manager.save_epoch(epoch, 1, rf, opt, scheduler=scheduler,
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