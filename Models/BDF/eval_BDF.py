# Models/BDF/eval_BDF.py — 用训练好的 BDF 权重在 test split 上采样并评估
#
# 每次运行只用固定的采样步数（--sample_steps），输出命名与模型无关，统一约定：
#   <save_path>/test/metrics_step{N}.csv   — 每例样本一行（106 行）+ 表尾 mean/std 两行；
#                                            列 = sample, mae, mse, rmse, psnr, ssim, lpips
#   <save_path>/test/sample_step{N}/       — 对比图（--save_mode 控制）：
#                                            'grid'  = 每 20 例拼一张 cat_{起始}-{止}.png（三位序号）
#                                            'single'= 每配对样本单独一张 sample_{序号}.png（三位）
#   <save_path>/test/eval.txt              — 运行日志
#
# BDF 多步采样语义：剩余比例步长积分（z_{k+1} = z_k + D(z_k, t=k/n, cond)/(n-k)，D 精确时 n 步恰好到达）；
# n=1 自动退化为单步直达。bridge 的 add_noise 仅为训练期正则，采样不加噪。
#
# 公共采样/指标/存图逻辑在 util/sample_utils.py；本脚本只负责 BDF 特有部分（权重加载）。
# 权重：CkptManager.load_last(k=1) 的 ema_state_dict（与训练期验证口径一致）

import os, sys, logging, setproctitle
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
import torch_npu
from torch_npu.contrib import transfer_to_npu
import argparse
import sys
from os.path import join
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Models.BDF.BDF import BDF
from util.build_utils import build_net, build_dataset, as_dict
from util.train_utils import load_config, CkptManager, get_device, setup_seed, logger_setup
from util.sample_utils import sample_and_eval, save_metrics_csv


def main():
    setproctitle.setproctitle('lkx BDF 12/24')  # todo
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str,
        default=str(PROJECT_ROOT / 'config/BDF/261224_BDF_facades.yaml'))
    parser.add_argument('--sample_steps', type=int, default=50,
        help='固定采样步数 n（BDF 剩余比例步长积分；n=1 即单步直达），文件名记为 metrics_step{n}.csv')
    parser.add_argument('--save_mode', type=str, default='grid', choices=['grid', 'single'],
        help="对比图输出方式：'grid'=每 20 例拼一张 cat_{起}-{止}.png；'single'=每样本单独一张 sample_{序号}.png")
    args = parser.parse_args()
    cfg = load_config(args.config)

    # 与 train_BDF.py 完全一致的运行目录约定：<PROJECT_ROOT>/<save_dir>/<save_name>
    save_path = Path(join(PROJECT_ROOT, cfg.save_dir, cfg.save_name))
    tag = f'step{args.sample_steps}'
    test_dir = save_path / 'test'
    img_dir = test_dir / f'sample_{tag}'
    img_dir.mkdir(parents=True, exist_ok=True)
    logger_setup(str(test_dir), 'eval')

    dev = get_device(cfg.device)
    setup_seed(cfg.seed)

    bdf = BDF(build_net(cfg), num_sample_steps=cfg.num_sample_steps,
              loss_config=as_dict(cfg.loss_config),
              bridge_config=as_dict(cfg.bridge_config)).to(dev)

    # 加载训练好的 EMA 权重（与训练期验证口径一致）
    ckpt_manager = CkptManager(join(str(save_path), 'ckpt'))
    ckpt = ckpt_manager.load_last(1, map_location=dev)
    bdf.load_state_dict(ckpt['ema_state_dict'])
    bdf.eval()
    logging.info(f'已加载 EMA 权重：epoch={ckpt.get("epoch")}, '
                 f'global_steps={ckpt.get("global_steps")}, sample_steps={args.sample_steps}')

    dl = torch.utils.data.DataLoader(
        build_dataset(cfg, 'test'), batch_size=1, shuffle=False, num_workers=0)

    def sample_fn(cond):  # 公共循环只依赖这个签名
        pred, _ = bdf.sample(cond, sample_steps=args.sample_steps)
        return pred

    records = sample_and_eval(dl, dev, img_dir, sample_fn, save_mode=args.save_mode)
    save_metrics_csv(records, test_dir / f'metrics_{tag}.csv')
    logging.info(f'评估完成：{len(records)} 例，输出目录 {test_dir}')


if __name__ == '__main__':
    main()
