# util/vis_utils.py
"""
可视化分发层：train 脚本只调 run_visualization，由配置 vis_type 决定走哪套图。
新增数据类型时，在此注册分支 + 实现对应 xxx_plots.py（参照 toy_plots 的模式）。
"""


def run_visualization(cfg, model, batch, vis_dir, epoch, device):
    """
    Args:
        cfg   : 实验配置（读取 vis_type 分发；vis_model_name 可选，作为图标题中的模型名）
        model : 评估用模型（toy/真实通用，须实现 sample(cond, sample_steps[, return_traj])）
        batch : 一个验证 batch（各数据集自行解析所需字段）
    """
    model_name = getattr(cfg, 'vis_model_name', 'model')
    if cfg.vis_type == 'toy':
        from util.toy_plots import run_toy_visualization
        run_toy_visualization(model, batch['cond'], batch['target'],
                              vis_dir, epoch, device)
    elif cfg.vis_type == 'toy_1step':
        from util.toy_plots import run_1step_visualization
        run_1step_visualization(model, batch['cond'], batch['target'],
                                vis_dir, epoch, device, model_name=model_name)
    elif cfg.vis_type == 'toy_multistep':
        from util.toy_plots import run_multistep_visualization
        run_multistep_visualization(model, batch['cond'], batch['target'],
                                    vis_dir, epoch, device, model_name=model_name)
    elif cfg.vis_type == 'image2d':
        from util.image_plots import run_img2d_vis
        run_img2d_vis(model, batch, vis_dir, epoch, device, cfg)
    elif cfg.vis_type == 'image3d':
        from util.image_plots import run_image3d_visualization
        run_image3d_visualization(model, batch, vis_dir, epoch, device, cfg)
    else:
        raise NotImplementedError(
            f"未知 vis_type: {cfg.vis_type}（在 run_visualization 中注册分支）")