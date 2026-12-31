# FastGen

快速条件生成模型研究（面向医学影像）。

## 一、仓库结构

```
FastGen/
├── Models/                        # 各生成模型的封装、训练与评估脚本（每模型一目录）
│   ├── BDF/                       # BDF
│   │   ├── BDF.py
│   │   ├── losses.py              # BDF 训练损失
│   │   ├── train_BDF.py
│   │   └── eval_BDF.py            # 采样评估
│   ├── CM/                        # Consistency Models（Song et al., 2023）
│   │   ├── CM.py
│   │   └── train_CM.py
│   ├── DDPM/                      # DDPM（Ho et al., 2020）
│   │   ├── DDPM.py
│   │   └── train_DDPM.py
│   ├── Drift/                     # Drift（Generative Modeling via Drifting）
│   │   ├── Drift.py
│   │   └── train_Drift.py
│   ├── EDM/                       # EDM（Karras et al., 2022）
│   │   ├── EDM.py
│   │   ├── train_EDM.py
│   │   └── eval_EDM.py
│   ├── GAN/                       # pix2pix（Isola et al., 2017）
│   │   ├── pix2pix.py
│   │   └── train_pix2pix.py
│   ├── Generator/                 # 共享生成 backbone
│   │   ├── Generator.py
│   │   └── Unet2D.py              # 全模型共用 Unet2D（aug_mlp 无 bias 设计）
│   ├── MeanFlows/                 # MeanFlows
│   ├── RF/                        # Rectified Flow（Liu et al., 2022）
│   │   ├── RectifiedFlow.py
│   │   └── train_RF.py
│   └── RegGen/                    # RegGen（回归式生成基线）
│       ├── RegGen.py
│       └── train_RegGen.py
├── config/                        # 实验配置；命名规则 config/{模型名}/{YYMMDD}_{模型名}_{数据集}.yaml
│   ├── BDF/
│   │   ├── 261217_BDF_toy.yaml
│   │   └── 261224_BDF_facades.yaml
│   ├── CM/261224_CM_facades.yaml
│   ├── Drift/
│   │   ├── 261217_Drift_toy.yaml
│   │   └── 261224_Drift_facades.yaml
│   ├── EDM/261224_EDM_facades.yaml
│   ├── MeanFlows/261217_MF_toy.yaml
│   ├── RF/261217_RF_toy.yaml
│   └── RegGen/
│       ├── 261217_RegGen_toy.yaml
│       └── 261224_RegGen_facades.yaml
├── data/Dataset/
│   ├── I2I_dataset.py             # facades 配对数据集
│   └── toy_dataset.py             # 配对 toy 数据集
└── util/
    ├── augment.py                 # 配对 AugmentPipe
    ├── build_utils.py             # 模型/增广构建与维度推导
    ├── val_utils.py               # MAE/MSE/RMSE/PSNR/SSIM/LPIPS/GMSD/BRISQUE
    ├── sample_utils.py            # 统一采样评估（逐样本指标 + 对比拼图）
    ├── train_utils.py             # 配置读写、断点管理、epoch CSV 日志
    ├── vis_utils.py               # 训练期可视化
    ├── image_plots.py / toy_plots.py
    ├── LossManager.py
    └── check.py
```
