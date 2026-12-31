# util/train_utils.py
"""
训练实用工具：配置保存加载、断点保存恢复、写入csv管理类
"""
import os, csv, yaml, shutil, datetime, logging, re
from os.path import join
from collections import OrderedDict
from easydict import EasyDict
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import torch


# -------- 加载配置文件 --------
def load_config(config_path):
    """
    载入配置文件，返回字典形式。
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return EasyDict(config)

# -------- 保存配置文件 --------
def save_config(config_path, save_dir, savename='config'):
    """
    将配置文件保存为 YAML 格式，文件名包含当前时间。
    :param config_path: 配置字典的路径。
    :param save_dir: 保存目录。
    :param savename: 文件名前缀，默认为 "config"。
    """
    # 获取当前时间并格式化为字符串
    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # 构造文件名
    filename = f"{savename}_{current_time}.yaml"
    # 构造完整的保存路径
    save_path = os.path.join(save_dir, filename)

    # 确保保存目录存在
    os.makedirs(save_dir, exist_ok=True)

    shutil.copy(config_path, save_path)

    return save_path


class EpochCSVLogger:
    """
    极简Epoch级CSV记录器，支持断点恢复覆盖
    """
    def __init__(self, save_path, filename, resume=False):
        save_dir = join(save_path, '结果csv')
        os.makedirs(save_dir, exist_ok=True)
        self.filepath = join(save_dir, filename)
        self.resume = resume and os.path.exists(self.filepath)

        # 存储所有数据：OrderedDict保证epoch顺序
        self.data = OrderedDict()

        # 恢复模式：加载已有数据
        if self.resume:
            self._load()

    def _load(self):
        """加载已有CSV数据到内存"""
        with open(self.filepath, 'r', newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                epoch = int(row['epoch'])
                # 删除epoch列，其余作为该epoch的数据
                row.pop('epoch')
                self.data[epoch] = row

    def add_epoch(self, epoch, **kwargs):
        """
        记录/覆盖一个epoch的数据

        Args:
            epoch: 轮次（主键）
            **kwargs: 任意列名和值
        """
        # 字符串化所有值，保持原样
        row_data = {k: str(v) for k, v in kwargs.items()}

        if epoch in self.data:
            # 覆盖：更新已有epoch
            self.data[epoch].update(row_data)
        else:
            # 新增：创建新epoch
            self.data[epoch] = row_data

        # 立即写入磁盘（防崩溃丢失）
        self._flush()

    def _flush(self):
        """刷新到文件"""
        if not self.data:
            return

        # 收集所有列名（按首次出现的epoch顺序）
        all_keys = set()
        for row in self.data.values():
            all_keys.update(row.keys())
        fieldnames = ['epoch'] + sorted(all_keys)  # epoch第一，其余按字母序

        # 写入文件
        with open(self.filepath, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for epoch, row in self.data.items():
                row_with_epoch = {'epoch': epoch}
                row_with_epoch.update(row)
                writer.writerow(row_with_epoch)


class CkptManager:
    """
    统一管理分类器训练的 checkpoint 文件（单模型版本，适配 k 折交叉验证）。
    目录结构: {ckpt_dir}/
        last_model_k={k}.pth     每 epoch 完整更新（模型+optimizer+scheduler+global_steps），断点恢复用
        epoch{k}_{epoch:04d}.pt  每 epoch 模型权重快照（仅权重，不含优化器），阶段性记录用
        best_model_k={k}.pt      最优模型（由训练脚本按验证指标触发 save_best）
    参数:
        ckpt_dir:         checkpoint 保存目录
        max_keep_epochs:  保留最近 N 个 epoch 快照，0 = 全部保留
        save_freq:        epoch 快照保存频率（每 save_freq 轮保存一次）
    """
    def __init__(self, ckpt_dir, max_keep_epochs=0, save_freq=1):
        self.ckpt_dir = ckpt_dir
        os.makedirs(ckpt_dir, exist_ok=True)
        self.max_keep_epochs = int(max_keep_epochs)
        self.save_freq = max(1, int(save_freq))

    # -------- 路径 --------
    def last_path(self, k) -> str:
        return os.path.join(self.ckpt_dir, f'last_model_k={k}.pth')

    def epoch_path(self, k, epoch: int) -> str:
        return os.path.join(self.ckpt_dir, f'k{k}_ep{epoch:04d}.pt')

    def best_path(self, k) -> str:
        return os.path.join(self.ckpt_dir, f'best_model_k={k}.pt')

    @staticmethod
    def _strip_module(state_dict):
        """统一 strip module. 前缀（兼容 DataParallel / DDP）"""
        return {k.replace('module.', ''): v for k, v in state_dict.items()}

    # -------- 保存 --------
    def save_epoch(self, epoch, k, model, optimizer=None, scheduler=None,
                   global_steps=None, best_val=None, extra=None):
        """
        保存当前 epoch 的完整快照（last_model_k={k}.pth）和可选的轻量 epoch 快照。

        参数:
            epoch:         当前轮次
            k:             当前折数
            model:         模型
            optimizer:     优化器（可选）
            scheduler:     学习率调度器（可选）
            global_steps:  全局步数（可选）
            best_val:      当前最优验证指标值（可选）
            extra:         额外字典数据（可选）
        """
        payload = {
            'epoch':        int(epoch),
            'k':            int(k),
            'state_dict':   self._strip_module(model.state_dict()),
        }
        if optimizer is not None:
            payload['optimizer_state_dict'] = optimizer.state_dict()
        if scheduler is not None:
            payload['scheduler_state_dict'] = scheduler.state_dict()
        if global_steps is not None:
            payload['global_steps'] = int(global_steps)
        if best_val is not None:
            payload['best_val'] = float(best_val)
        if extra:
            payload.update(extra)

        torch.save(payload, self.last_path(k))

        # 轻量 epoch 快照（仅权重），按 save_freq 保存
        if epoch % self.save_freq == 0 or epoch == 1:
            torch.save({
                'epoch':      int(epoch),
                'k':          int(k),
                'state_dict': payload['state_dict'],
            }, self.epoch_path(k, epoch))
            self._gc_epochs(k)

    def save_best(self, model, k, extra=None):
        """保存最优模型（仅权重，不含优化器状态）。"""
        payload = {'state_dict': self._strip_module(model.state_dict())}
        if extra:
            payload.update(extra)
        torch.save(payload, self.best_path(k))

    # -------- 加载 --------
    def load_last(self, k, map_location=None):
        """加载第 k 折的最新完整快照。找不到文件时返回 None。"""
        path = self.last_path(k)
        if not os.path.exists(path):
            return None
        ckpt = torch.load(path, map_location=map_location)
        ckpt['state_dict'] = self._strip_module(ckpt['state_dict'])
        return ckpt

    def load_best(self, k, map_location=None):
        """加载第 k 折的最优模型。找不到文件时返回 None。"""
        path = self.best_path(k)
        if not os.path.exists(path):
            return None
        ckpt = torch.load(path, map_location=map_location)
        ckpt['state_dict'] = self._strip_module(ckpt['state_dict'])
        return ckpt

    def resume_from_ckpt(self, ckpt, model, optimizer=None, scheduler=None):
        """
        从完整快照恢复模型、优化器、调度器。

        返回:
            (start_epoch, global_steps, best_val):
                ckpt 为 None 时返回 (1, 1, float('inf'))
        """
        if ckpt is None:
            return 1, 1, float('inf')

        model.load_state_dict(ckpt['state_dict'])
        if optimizer is not None and 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if scheduler is not None and 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])

        start_epoch = int(ckpt['epoch']) + 1   # 下一轮要开始的 epoch 号
        global_steps = int(ckpt.get('global_steps', 1))
        best_val = float(ckpt.get('best_val', float('inf')))

        logging.info(f"Checkpoint loaded: epoch {ckpt['epoch']}, "
                     f"training from epoch {start_epoch}")
        return start_epoch, global_steps, best_val

    # -------- 清理 --------
    def _gc_epochs(self, k):
        """清理第 k 折超出 max_keep_epochs 限制的旧 epoch 快照。"""
        if self.max_keep_epochs <= 0:
            return
        epochs = []
        for f in os.listdir(self.ckpt_dir):
            m = re.match(rf'k{k}_ep(\d+)\.pt', f)
            if m:
                epochs.append(int(m.group(1)))
        epochs.sort()
        for e in epochs[:-self.max_keep_epochs]:
            os.remove(self.epoch_path(k, e))


def add_column_titles(grid_np, titles, fontsize=None, font_color=(0, 255, 255)):
    """
    grid_tensor: [3, H, W]  已拼好的大图
    titles: List[str]  长度=列数
    返回: PIL.Image  带文字标注
    """
    pil = Image.fromarray(grid_np)   # 已经是 (H,W,3) 的 uint8
    draw = ImageDraw.Draw(pil)
    font = fontsize if fontsize is None else ImageFont.load_default()

    ncol = len(titles)
    w, h = pil.size          # (W, H)
    col_w = w // ncol
    y = 5                    # 顶部留边
    for idx, title in enumerate(titles):
        x = idx * col_w
        draw.text((x, y), title, font=font, fill=font_color)

    return pil


def setup_seed(seed: int):
    """设置随机种子"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def logger_setup(savepath, log):
    ldir = savepath
    if not os.path.exists(ldir):
        os.makedirs(ldir)

    lfile = log + '.txt'
    lfile = os.path.join(ldir, lfile)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(message)s',
        filename=lfile,
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logging.getLogger('').addHandler(console)


def get_device(device_id: int = 0) -> torch.device:
    """按优先级返回可用设备：NPU > CUDA > CPU（自动 set_device）"""
    try:
        import torch_npu
        if torch_npu.npu.is_available():
            torch_npu.npu.set_device(device_id)
            return torch.device(f'npu:{device_id}')
    except ImportError:
        pass
    if torch.cuda.is_available():
        return torch.device(f'cuda:{device_id}')
    return torch.device('cpu')
