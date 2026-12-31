# util/augment.py — EDM 官方 AugmentPipe 的配对移植版（NVlabs/edm training/augment.py）
#
# 与官方的差异仅一处：官方面向单图无条件生成，本框架是配对 I2I——
# cond 与 img 必须吃同一组几何参数（否则对齐被破坏），像素增广只作用于 img。
#
# 防泄漏原理：干净图先增广再加噪喂网络；labels 向量告诉网络对每张图做了哪种
# 几何变换（未触发=0，全 0=恒等=推理状态），网络无需浪费容量推断增广参数。
# 像素增广（brightness/contrast/lumaflip/hue/saturation）不移动像素位置，不进 labels。
#
# 输入约定：cond/img 同尺寸，值域 [-1,1]（与训练数据一致）。
# 触发概率：每个 op 的实际触发率 = op_multiplier * p（xflip 乘子默认 1e8 即恒触发）。

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# sym6 小波低通系数（几何亚像素变换用上采样-变换-下采样实现，避免锯齿/泄漏）
wavelets = {
    'sym6': [-0.015404109327027782, -0.0034907120849701702, 0.11799011114819057,
             0.048311742585633, -0.4910559419267466, -0.787641141030194,
             -0.3379294217276218, 0.07263752278640532, 0.021060292512570564,
             -0.04472490167528628, -0.0017674718642428035, 0.007800708325167668],
}


def _matrix(*rows, device):
    """构造 (可能按 batch 广播的) 变换矩阵；元素可为标量或 [N] 张量。"""
    elems = [x for row in rows for x in row]
    ref = [x for x in elems if isinstance(x, torch.Tensor)]
    if len(ref) == 0:
        return torch.tensor(rows, dtype=torch.float32, device=device)
    assert all(isinstance(x, torch.Tensor) or np.isscalar(x) for x in elems)
    shape = ref[0].shape
    elems = [x if isinstance(x, torch.Tensor)
             else torch.full(shape, float(x), dtype=torch.float32, device=device)
             for x in elems]
    return torch.stack(elems, dim=-1).reshape(shape + (len(rows), -1))


def translate2d(tx, ty, device=None):
    return _matrix([1, 0, tx], [0, 1, ty], [0, 0, 1], device=device)


def scale2d(sx, sy, device=None):
    return _matrix([sx, 0, 0], [0, sy, 0], [0, 0, 1], device=device)


def rotate2d(theta, device=None):
    return _matrix([torch.cos(theta), -torch.sin(theta), 0],
                   [torch.sin(theta), torch.cos(theta), 0],
                   [0, 0, 1], device=device)


def rotate3d(v, theta):
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    s, c, cc = torch.sin(theta), torch.cos(theta), 1 - torch.cos(theta)
    return _matrix(
        [vx * vx * cc + c, vx * vy * cc - vz * s, vx * vz * cc + vy * s, 0],
        [vy * vx * cc + vz * s, vy * vy * cc + c, vy * vz * cc - vx * s, 0],
        [vz * vx * cc - vy * s, vz * vy * cc + vx * s, vz * vz * cc + c, 0],
        [0, 0, 0, 1],
        device=theta.device)


def translate2d_inv(tx, ty, device=None):
    return translate2d(-tx, -ty, device=device)


def scale2d_inv(sx, sy, device=None):
    return scale2d(1 / sx, 1 / sy, device=device)


def rotate2d_inv(theta, device=None):
    return rotate2d(-theta, device=device)


class AugmentPipe(nn.Module):
    """配对增广管线：几何变换共享参数作用于 (cond, img)，像素增广只作用于 img。

    forward(cond, img) -> (cond_aug, img_aug, labels)，labels 宽度 = self.label_dim。
    """

    def __init__(self, p=1.0,
                 xflip=0.0, yflip=0.0, rotate_int=0.0,
                 translate_int=0.0, translate_int_max=0.125,
                 scale=0.0, rotate_frac=0.0, rotate_frac_max=1.0,
                 aniso=0.0, aniso_std=0.2, aniso_rotate_prob=0.5,
                 translate_frac=0.0, translate_frac_std=0.125, scale_std=0.2,
                 brightness=0.0, contrast=0.0, lumaflip=0.0, hue=0.0, saturation=0.0,
                 brightness_std=0.2, contrast_std=0.5, hue_max=1.0, saturation_std=1.0):
        super().__init__()
        self.p = float(p)                       # 总概率乘子
        # 像素 blitting（逐像素搬运，天然对齐）
        self.xflip = float(xflip)               # 概率乘子（默认用法给 1e8 -> 恒触发）
        self.yflip = float(yflip)
        self.rotate_int = float(rotate_int)     # 90° 整数旋转
        self.translate_int = float(translate_int)
        self.translate_int_max = float(translate_int_max)
        # 几何变换（亚像素，条件向量来源）
        self.scale = float(scale)               # 各向同性缩放
        self.rotate_frac = float(rotate_frac)   # 任意角旋转
        self.rotate_frac_max = float(rotate_frac_max)  # 1 = ±180°；±15° 应设 15/180≈0.083
        self.aniso = float(aniso)               # 各向异性缩放
        self.aniso_std = float(aniso_std)
        self.aniso_rotate_prob = float(aniso_rotate_prob)
        self.translate_frac = float(translate_frac)
        self.translate_frac_std = float(translate_frac_std)
        self.scale_std = float(scale_std)
        # 像素增广（不进条件向量）
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.lumaflip = float(lumaflip)
        self.hue = float(hue)
        self.saturation = float(saturation)
        self.brightness_std = float(brightness_std)
        self.contrast_std = float(contrast_std)
        self.hue_max = float(hue_max)
        self.saturation_std = float(saturation_std)

    @property
    def label_dim(self):
        """条件向量宽度（取决于启用的几何/blitting op；像素增广不计入）。"""
        dims = {'xflip': 1, 'yflip': 1, 'rotate_int': 2, 'translate_int': 2,
                'scale': 1, 'rotate_frac': 2, 'aniso': 2, 'translate_frac': 2}
        return sum(d for op, d in dims.items() if getattr(self, op) > 0)

    # ------------------------------------------------------------------
    # 像素 blitting：cond 与 img 共用同一组 w
    # ------------------------------------------------------------------
    def _blit(self, imgs, N, device, labels):
        if self.xflip > 0:
            w = torch.randint(2, [N, 1, 1, 1], device=device)
            w = torch.where(torch.rand([N, 1, 1, 1], device=device) < self.xflip * self.p,
                            w, torch.zeros_like(w))
            imgs = [torch.where(w == 1, im.flip(3), im) for im in imgs]
            labels += [w]

        if self.yflip > 0:
            w = torch.randint(2, [N, 1, 1, 1], device=device)
            w = torch.where(torch.rand([N, 1, 1, 1], device=device) < self.yflip * self.p,
                            w, torch.zeros_like(w))
            imgs = [torch.where(w == 1, im.flip(2), im) for im in imgs]
            labels += [w]

        if self.rotate_int > 0:
            w = torch.randint(4, [N, 1, 1, 1], device=device)
            w = torch.where(torch.rand([N, 1, 1, 1], device=device) < self.rotate_int * self.p,
                            w, torch.zeros_like(w))
            imgs = [torch.where((w == 1) | (w == 2), im.flip(3), im) for im in imgs]
            imgs = [torch.where((w == 2) | (w == 3), im.flip(2), im) for im in imgs]
            imgs = [torch.where((w == 1) | (w == 3), im.transpose(2, 3), im) for im in imgs]
            labels += [(w == 1) | (w == 2), (w == 2) | (w == 3)]

        if self.translate_int > 0:
            C, H, W = imgs[0].shape[1:]
            w = torch.rand([2, N, 1, 1, 1], device=device) * 2 - 1
            w = torch.where(torch.rand([1, N, 1, 1, 1], device=device) < self.translate_int * self.p,
                            w, torch.zeros_like(w))
            tx = w[0].mul(W * self.translate_int_max).round().to(torch.int64)
            ty = w[1].mul(H * self.translate_int_max).round().to(torch.int64)
            out = []
            for im in imgs:
                b, c, y, x = torch.meshgrid(*(torch.arange(s, device=device) for s in im.shape),
                                            indexing='ij')
                x = W - 1 - (W - 1 - (x - tx) % (W * 2 - 2)).abs()
                y = H - 1 - (H - 1 - (y + ty) % (H * 2 - 2)).abs()
                out.append(im.flatten()[(((b * C) + c) * H + y) * W + x])
            imgs = out
            labels += [tx.div(W * self.translate_int_max), ty.div(H * self.translate_int_max)]
        return imgs, labels

    # ------------------------------------------------------------------
    # 几何变换：采样共享参数 -> 构造复合 G_inv -> 逐图执行
    # ------------------------------------------------------------------
    def _geo_params(self, N, H, W, device, labels):
        G_inv = torch.eye(3, device=device).expand(N, 3, 3)  # 占位，恒等时走 I_3 分支

        if self.scale > 0:
            w = torch.randn([N], device=device)
            w = torch.where(torch.rand([N], device=device) < self.scale * self.p, w,
                            torch.zeros_like(w))
            G_inv = G_inv @ scale2d_inv(w.mul(self.scale_std).exp2(),
                                        w.mul(self.scale_std).exp2(), device=device)
            labels += [w]

        if self.rotate_frac > 0:
            w = (torch.rand([N], device=device) * 2 - 1) * (np.pi * self.rotate_frac_max)
            w = torch.where(torch.rand([N], device=device) < self.rotate_frac * self.p, w,
                            torch.zeros_like(w))
            G_inv = G_inv @ rotate2d_inv(-w, device=device)
            labels += [w.cos() - 1, w.sin()]

        if self.aniso > 0:
            w = torch.randn([N], device=device)
            r = (torch.rand([N], device=device) * 2 - 1) * np.pi
            w = torch.where(torch.rand([N], device=device) < self.aniso * self.p, w,
                            torch.zeros_like(w))
            r = torch.where(torch.rand([N], device=device) < self.aniso_rotate_prob, r,
                            torch.zeros_like(r))
            s = w.mul(self.aniso_std).exp2()
            G_inv = (G_inv @ rotate2d_inv(r, device=device)
                     @ scale2d_inv(s, 1 / s, device=device)
                     @ rotate2d_inv(-r, device=device))
            labels += [w * r.cos(), w * r.sin()]

        if self.translate_frac > 0:
            w = torch.randn([2, N], device=device)
            w = torch.where(torch.rand([1, N], device=device) < self.translate_frac * self.p, w,
                            torch.zeros_like(w))
            G_inv = G_inv @ translate2d_inv(w[0].mul(W * self.translate_frac_std),
                                            w[1].mul(H * self.translate_frac_std), device=device)
            labels += [w[0], w[1]]
        return G_inv, labels

    def _apply_geo(self, images, G_inv, H, W):
        """小波上采样 -> affine_grid 变换 -> 小波下采样（官方实现，保证亚像素精度）。"""
        N, C = images.shape[0], images.shape[1]
        Hz = torch.tensor(wavelets['sym6'], dtype=torch.float32, device=images.device)
        Hz_pad = len(Hz) // 4
        cx, cy = (W - 1) / 2, (H - 1) / 2
        cp = _matrix([-cx, -cy, 1], [cx, -cy, 1], [cx, cy, 1], [-cx, cy, 1],
                     device=images.device)          # [4, 3]
        cp = G_inv @ cp.t()                          # [N, 3, 4]
        margin = cp[:, :2, :].permute(1, 0, 2).flatten(1)          # [xy, N*4]
        margin = torch.cat([-margin, margin]).max(dim=1).values    # [4]
        margin = margin + torch.tensor([Hz_pad * 2 - cx, Hz_pad * 2 - cy] * 2,
                                       dtype=torch.float32, device=images.device)
        margin = margin.clamp(min=0)
        margin = torch.minimum(margin, torch.tensor([W - 1, H - 1] * 2,
                                                    dtype=torch.float32, device=images.device))
        mx0, my0, mx1, my1 = [float(v) for v in margin.ceil().to(torch.int32)]

        images = F.pad(images, [int(mx0), int(mx1), int(my0), int(my1)], mode='reflect')
        G_inv = translate2d((mx0 - mx1) / 2, (my0 - my1) / 2, device=images.device) @ G_inv

        # 2x 上采样（sym6 插值核）
        conv_weight = Hz.flip(0)[None, None, :].repeat(C, 1, 1)
        conv_pad = (len(Hz) + 1) // 2
        images = torch.stack([images, torch.zeros_like(images)], dim=4).reshape(
            N, C, images.shape[2], -1)[:, :, :, :-1]
        images = F.conv2d(images, conv_weight.unsqueeze(2), groups=C, padding=[0, conv_pad])
        images = torch.stack([images, torch.zeros_like(images)], dim=3).reshape(
            N, C, -1, images.shape[3])[:, :, :-1, :]
        images = F.conv2d(images, conv_weight.unsqueeze(3), groups=C, padding=[conv_pad, 0])
        G_inv = scale2d(2, 2, device=images.device) @ G_inv @ scale2d_inv(2, 2, device=images.device)
        G_inv = translate2d(-0.5, -0.5, device=images.device) @ G_inv @ translate2d_inv(
            -0.5, -0.5, device=images.device)

        # 执行变换
        shape = [N, C, (H + Hz_pad * 2) * 2, (W + Hz_pad * 2) * 2]
        G_inv = scale2d(2 / images.shape[3], 2 / images.shape[2], device=images.device) @ G_inv @ \
            scale2d_inv(2 / shape[3], 2 / shape[2], device=images.device)
        grid = F.affine_grid(theta=G_inv[:, :2, :], size=shape, align_corners=False)
        images = F.grid_sample(images, grid, mode='bilinear', padding_mode='zeros',
                               align_corners=False)

        # 2x 下采样 + 裁剪回原尺寸
        conv_weight = Hz[None, None, :].repeat(C, 1, 1)
        conv_pad = (len(Hz) - 1) // 2
        images = F.conv2d(images, conv_weight.unsqueeze(2), groups=C, stride=[1, 2],
                          padding=[0, conv_pad])[:, :, :, Hz_pad:-Hz_pad]
        images = F.conv2d(images, conv_weight.unsqueeze(3), groups=C, stride=[2, 1],
                          padding=[conv_pad, 0])[:, :, Hz_pad:-Hz_pad, :]
        return images

    # ------------------------------------------------------------------
    # 像素增广：只作用于 img（cond 是标签图，无颜色概念）
    # ------------------------------------------------------------------
    def _color(self, img, N, device, labels):
        I_4 = torch.eye(4, device=device)
        M = I_4
        luma_axis = torch.tensor([1, 1, 1, 0], dtype=torch.float32, device=device) / np.sqrt(3)

        if self.brightness > 0:
            w = torch.randn([N], device=device)
            w = torch.where(torch.rand([N], device=device) < self.brightness * self.p, w,
                            torch.zeros_like(w))
            b = w * self.brightness_std
            M = _matrix([1, 0, 0, b], [0, 1, 0, b], [0, 0, 1, b], [0, 0, 0, 1],
                        device=device) @ M
            labels += [w]

        if self.contrast > 0:
            w = torch.randn([N], device=device)
            w = torch.where(torch.rand([N], device=device) < self.contrast * self.p, w,
                            torch.zeros_like(w))
            c = w.mul(self.contrast_std).exp2()
            M = scale2d(c, c, device=device) @ M
            labels += [w]

        if self.lumaflip > 0:
            w = torch.randint(2, [N, 1, 1], device=device)
            w = torch.where(torch.rand([N, 1, 1], device=device) < self.lumaflip * self.p, w,
                            torch.zeros_like(w))
            M = (I_4 - 2 * torch.ger(luma_axis, luma_axis) * w) @ M
            labels += [w]

        if self.hue > 0:
            w = (torch.rand([N], device=device) * 2 - 1) * (np.pi * self.hue_max)
            w = torch.where(torch.rand([N], device=device) < self.hue * self.p, w,
                            torch.zeros_like(w))
            M = rotate3d(luma_axis, w) @ M
            labels += [w.cos() - 1, w.sin()]

        if self.saturation > 0:
            w = torch.randn([N, 1, 1], device=device)
            w = torch.where(torch.rand([N, 1, 1], device=device) < self.saturation * self.p, w,
                            torch.zeros_like(w))
            ger = torch.ger(luma_axis, luma_axis)
            M = (ger + (I_4 - ger) * w.mul(self.saturation_std).exp2()) @ M
            labels += [w]

        if M is not I_4:
            C, H, W = img.shape[1:]
            img = img.reshape(N, C, H * W)
            if C == 3:
                img = M[:, :3, :3] @ img + M[:, :3, 3:]
            elif C == 1:
                M = M[:, :3, :].mean(dim=1, keepdims=True)
                img = img * M[:, :, :3].sum(dim=2, keepdims=True) + M[:, :, 3:]
            else:
                raise ValueError('Image must be RGB (3 channels) or L (1 channel)')
            img = img.reshape(N, C, H, W)
        return img, labels

    def forward(self, cond, img):
        assert cond.shape == img.shape, 'cond 与 img 必须同尺寸（配对增广）'
        N, C, H, W = img.shape
        device = img.device
        labels = [torch.zeros([N, 0], device=device)]

        imgs, labels = self._blit([cond, img], N, device, labels)

        geo_used = any(getattr(self, op) > 0 for op in
                       ('scale', 'rotate_frac', 'aniso', 'translate_frac'))
        if geo_used:
            G_inv, labels = self._geo_params(N, H, W, device, labels)
            imgs = [self._apply_geo(im, G_inv, H, W) for im in imgs]

        img_out, labels = self._color(imgs[1], N, device, labels)

        labels = torch.cat([x.to(torch.float32).reshape(N, -1) for x in labels], dim=1)
        assert labels.shape[1] == self.label_dim, \
            f'labels 维度 {labels.shape[1]} 与 label_dim {self.label_dim} 不一致'
        return imgs[0], img_out, labels


# ----------------------------------------------------------------------------
# 框架级增广管理：所有对比模型的数据增广统一由 AugmentPipe 接管
# （数据集不再维护任何增广代码，永远返回干净配对数据）
# ----------------------------------------------------------------------------

class AugmentMixin:
    """模型封装类混入：forward 开头一行 cond, target, aug_vec = self.maybe_augment(cond, target)。

    - self.training=True（训练循环）时应用增广；eval() 后自动关闭 -> val 损失在干净数据上计算，
      跨运行可比（train 脚本本就有 train()/eval() 切换，无需任何额外代码）。
    - augment_pipe=None（未配置/旧 ckpt 评估）时恒等返回，行为与未混入完全一致。
    """

    # 注意：不要写类属性 augment_pipe = None——nn.Module.__setattr__ 会把注入的 pipe
    # 注册进 _modules，而类属性会优先命中、把注册好的子模块遮蔽成 None（静默失效）。
    # 未注入 pipe 的封装类由下方 getattr(..., None) 兜底。

    def maybe_augment(self, cond, target):
        pipe = getattr(self, 'augment_pipe', None)  # 由训练脚本经 build_augment_pipe(cfg) 注入
        if pipe is None or not self.training:
            return cond, target, None
        return pipe(cond, target)


def build_augment_pipe(cfg):
    """cfg -> AugmentPipe：yaml 存在 augment_pipe 配置块即启用，否则返回 None。

    概率口径：各 op 实际触发率 = 乘子 × p（p 即 yaml 里 augment_pipe.p，单一来源）。
    """
    spec = getattr(cfg, 'augment_pipe', None)
    return AugmentPipe(**spec) if spec else None