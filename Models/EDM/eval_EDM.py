# Models/EDM/eval_EDM.py — 用训练好的 EDM 权重在 test split 上采样并评估
#
# 每次运行只用固定的采样步数（--sample_steps），输出命名与模型无关，统一约定：
#   <save_path>/test/metrics_step{N}.csv   — 每例样本一行（106 行）+ 表尾 mean/std 两行；
#                                            列 = sample, mae, mse, rmse, psnr, ssim, lpips
#   <save_path>/test/sample_step{N}/       — 对比图（--save_mode 控制）：
#                                            'grid'  = 每 20 例拼一张 cat_{起始}-{终止}.png（三位序号，如 cat_000-019.png）
#                                            'single'= 每配对样本单独一张 sample_{序号}.png（三位，如 sample_000.png）
#   <save_path>/test/eval.txt              — 运行日志
# 开启 --churn 时文件名/目录名追加 _churn（churn 超参取 Karras 2022 Table 1, VE）。
#
# 公共采样/指标/拼图逻辑在 util/sample_utils.py；本脚本只负责 EDM 特有部分（权重加载、churn 设置）。
# 权重：CkptManager.load_last(k=1) 的 ema_state_dict（与训练期验证口径一致）

import os, sys, logging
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

from Models.EDM.EDM import EDM
from util.build_utils import build_net, build_dataset
from util.train_utils import load_config, CkptManager, get_device, setup_seed, logger_setup
from util.sample_utils import sample_and_eval, save_metrics_csv

# churn 超参（Karras 2022 Table 1, VE）
CHURN = dict(S_churn=80.0, S_tmin=0.05, S_tmax=50.0, S_noise=1.003)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str,
                        default=str(PROJECT_ROOT / 'config/EDM/261221_EDM_facades.yaml'))
    parser.add_argument('--sample_steps', type=int, default=50,
                        help='固定采样步数 N（Heun: NFE=2N-1），文件名记为 metrics_step{N}.csv')
    parser.add_argument('--churn', default=False,
                        help='启用 churn（S_churn=80, S_tmin=0.05, S_tmax=50, S_noise=1.003），文件名追加 _churn')
    parser.add_argument('--save_mode', type=str, default='grid', choices=['grid', 'single'],
                        help="对比图输出方式：'grid'=每 20 例拼一张 cat_{起}-{止}.png；'single'=每样本单独一张 sample_{序号}.png")
    args = parser.parse_args()
    cfg = load_config(args.config)

    # 与 train_EDM.py 完全一致的运行目录约定：<PROJECT_ROOT>/<save_dir>/<save_name>
    save_path = Path(join(PROJECT_ROOT, cfg.save_dir, cfg.save_name))
    tag = f'step{args.sample_steps}' + ('_churn' if args.churn else '')
    test_dir = save_path / 'test'
    img_dir = test_dir / f'sample_{tag}'
    img_dir.mkdir(parents=True, exist_ok=True)
    logger_setup(str(test_dir), 'eval')   # 注意：logger_setup 无返回值，用 logging.info（根 logger）

    dev = get_device(cfg.device)
    setup_seed(cfg.seed)

    net = build_net(cfg).to(dev)
    edm = EDM(net, num_sample_steps=cfg.num_sample_steps, edm_config=cfg.edm_config).to(dev)

    # 加载训练好的 EMA 权重（与训练期验证口径一致）
    ckpt_manager = CkptManager(join(str(save_path), 'ckpt'))
    ckpt = ckpt_manager.load_last(1, map_location=dev)
    edm.load_state_dict(ckpt['ema_state_dict'])
    edm.eval()
    logging.info(f'已加载 EMA 权重：epoch={ckpt.get("epoch")}, '
                 f'global_steps={ckpt.get("global_steps")}, sample_steps={args.sample_steps}, churn={args.churn}')

    # churn 通过覆盖 EDM 属性实现，不改动采样器代码（EDM 特有逻辑，故留在本脚本）
    if args.churn:
        edm.S_churn, edm.S_tmin, edm.S_tmax, edm.S_noise = (
            CHURN['S_churn'], CHURN['S_tmin'], CHURN['S_tmax'], CHURN['S_noise'])
    else:
        edm.S_churn = 0.0

    dl = torch.utils.data.DataLoader(
        build_dataset(cfg, 'test'), batch_size=1, shuffle=False, num_workers=0)

    def sample_fn(cond):  # 公共循环只依赖这个签名
        pred, _ = edm.sample(cond, sample_steps=args.sample_steps)
        return pred

    records = sample_and_eval(dl, dev, img_dir, sample_fn, save_mode=args.save_mode)
    save_metrics_csv(records, test_dir / f'metrics_{tag}.csv')
    logging.info(f'评估完成：{len(records)} 例，输出目录 {test_dir}')


if __name__ == '__main__':
    main()