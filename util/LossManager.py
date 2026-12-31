# util/LossManager.py
"""
统一损失管理器。
职责：注册损失实现 -> 按配置加权 -> 记账返回 loss_dict。
具体损失函数由各模型目录的 losses.py 提供（实现层）。
保险机制：配置 enabled 但未注册实现 -> 立即 KeyError，杜绝静默失效。
"""
from typing import Callable, Dict, Any, Tuple, List
import torch


class LossContext:
    """损失计算上下文：训练步准备全部中间量，各损失函数按名自取所需字段。
    ctx.cfg 为当前损失项自身的配置子字典（可读取 sigma/prob 等私有超参）。"""
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class LossManager:
    def __init__(self, loss_config: Dict[str, Dict[str, Any]]):
        self.loss_config = loss_config or {}
        self.registry: Dict[str, Callable[[LossContext], torch.Tensor]] = {}

    def register(self, name: str, fn: Callable[[LossContext], torch.Tensor]):
        self.registry[name] = fn

    @property
    def active_names(self) -> List[str]:
        return [n for n, c in self.loss_config.items() if c.get('enabled', False)]

    def compute(self, ctx: LossContext) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = torch.zeros((), device=ctx.device)
        loss_dict: Dict[str, float] = {}
        for name, cfg in self.loss_config.items():
            if not cfg.get('enabled', False):
                continue
            if name not in self.registry:
                raise KeyError(
                    f"损失项 '{name}' 在配置中 enabled=True，但未注册实现函数。"
                    f"请在模型封装类中 self.loss_manager.register('{name}', fn)。")
            ctx.cfg = cfg                      # 注入该项私有配置（sigma/prob 等）
            l = self.registry[name](ctx)
            total = total + cfg.get('weight', 1.0) * l
            loss_dict[name] = l.item()
        loss_dict['total'] = total.item()
        return total, loss_dict
