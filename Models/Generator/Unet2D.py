# Models/Generator/Unet2D.py
"""
Unet2D：BDF / RF / MF / Drift / 回归 全基线共享的 2D 生成 backbone（公平性协议核心）。
====================================================================================
签名与 toy 的 Gen(z, t, x) 完全一致，五个封装类（BDF.py / RectifiedFlow.py /
MeanFlows.py / Drift.py / RegGen）零改动复用：
  - z       : (B, 3, H, W)  当前状态（BDF 为桥点，RF/MF 为噪声桥点，Drift 为 eps）
  - t       : (B, 1) 或 (B, 2)  时间（MF 将 (t, r) 打包进 t 槽位，与 toy 同约定）
  - x       : (B, 3, H, W)  条件图像（cond，通道拼接注入）
  - aug     : (B, aug_dim) 可选，EDM AugmentPipe 条件向量（aug_dim=0 的旧模型不传入，行为不变）

时间注入（方案 B：正弦嵌入 + FiLM）：
  t -> 逐通道 sinusoidal 嵌入 -> MLP -> time_dim，每个卷积 block 内经
  scale/shift  FiLM 调制（扩散模型标准做法，表达对 t 的依赖强于裸通道拼接）。
  1~2 个 t 通道通用：1 通道时以零通道补齐到 2，再进嵌入 MLP。
  [增广] aug_dim>0 时，增广条件向量经 aug_mlp 线性投影后叠加到 time_dim（EDM 官方
  AugmentPipe 做法：让网络"知道"对输入做了哪种几何变换，防增广泄漏）。

结构：U 型 encoder-decoder，skip connection（先与同级 skip 同分辨率拼接，再上采样，
  上采样卷积同时把通道降到下一级——标准 UNet 通道记账）；
  每级 = 两个 Conv-GN-FiLM-SiLU block（3x3），下采样 = stride-2 卷积（通道不变），
  上采样 = nearest x2 + 3x3 卷积（通道减半）；激活 SiLU（与 toy Gen 一致），
  归一化 GroupNorm（bs 小，与 batch 统计解耦）；
  通道数 base_channels * 2^i（i = 0..n_layers-1），瓶颈通道 = base * 2^(n_layers-1)。
公平性协议字段：base_channels（对应 toy hidden_dim）、n_layers（对应 toy n_layers），
  全部由配置驱动；卷积核固定 3x3，不暴露为自由度。

公平性注记：所有基线共享本文件的唯一实现——差异只允许出现在损失目标
（封装类 forward）与采样器（封装类 sample），backbone 结构/容量逐位一致。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    """时间正弦嵌入：支持 (B, 1) 或 (B, 2)（MF 打包 (t,r)），逐通道嵌入后拼接"""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t[:, None]
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) *
                          torch.arange(half, device=t.device).float() / max(half - 1, 1))
        args = t[..., None].float() * freqs                       # (B, T, half)
        return torch.cat([args.sin(), args.cos()], dim=-1).flatten(1)  # (B, T*dim)


class ConvBlock(nn.Module):
    """Conv3x3 -> GroupNorm -> FiLM(t) -> SiLU：时间以 scale/shift 注入"""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm = nn.GroupNorm(8, out_ch)
        self.film = nn.Linear(time_dim, out_ch * 2)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.conv(x))
        scale, shift = self.film(temb).chunk(2, dim=-1)
        h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return F.silu(h)


class Unet2D(nn.Module):
    """
    Args:
        in_channels   : z 与 x 拼接后的输入通道（默认 3+3=6）
        out_channels  : 输出通道（位移/速度场图像，默认 3）
        base_channels : 第一级通道数（公平协议字段，对应 toy hidden_dim）
        n_layers      : 下采样级数/深度（公平协议字段，对应 toy n_layers）；
                        256x256 建议 3（256->128->64->32 瓶颈）
        aug_dim       : EDM AugmentPipe 条件向量维度（不在 yaml 配置：由 build_utils
                        按 cfg.augment_pipe 块推导传入，块的开关组合唯一决定维度；
                        0=无增广条件，不建 aug_mlp）
    """

    def __init__(self,
                 in_channels: int = 6,
                 out_channels: int = 3,
                 base_channels: int = 64,
                 n_layers: int = 3,
                 aug_dim: int = 0):                                  # [增广] 0=无增广条件（由 build_utils 按 augment_pipe 块有无推导）
        super().__init__()
        chs = [base_channels * (2 ** i) for i in range(n_layers)]   # 各级通道（编码端）
        time_dim = base_channels * 4                              # 时间嵌入维度
        self.aug_dim = aug_dim

        # ---- 时间嵌入：正弦 + MLP（1~2 通道 t 通用：1 通道补零到 2） ----
        self.pos = SinusoidalPosEmb(base_channels)                   # 每通道嵌入 dim=base
        self.time_mlp = nn.Sequential(
            nn.Linear(2 * base_channels, time_dim),               # 按 2 通道上限定宽
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # [增广] 增广条件投影：aug_dim>0 时把 AugmentPipe 条件向量叠加进时间嵌入
        # bias=False：本仓库 AugmentPipe 有"不增广→零向量"分支，bias=False 使零向量 ≡
        # 采样/验证时不传向量（None），两条路径数学等价（偏离官方 bias=True——官方 pipe
        # 无"不增广"分支，语义不同）；若带 bias，采样端会引入一个常数偏移
        if aug_dim > 0:
            self.aug_mlp = nn.Linear(aug_dim, time_dim, bias=False)

        # ---- 输入：z 与 x 通道拼接 ----
        self.init_conv = nn.Conv2d(in_channels, chs[0], 3, padding=1)

        # ---- 编码器：每级两个 block + 下采样（末级不下采样，通道不变） ----
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        prev = chs[0]
        for i, ch in enumerate(chs):
            self.encoders.append(nn.ModuleList([
                ConvBlock(prev, ch, time_dim),
                ConvBlock(ch, ch, time_dim)]))
            self.downs.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1)
                              if i < len(chs) - 1 else nn.Identity())
            prev = ch

        # ---- 瓶颈：两个 block ----
        self.middle = nn.ModuleList([
            ConvBlock(chs[-1], chs[-1], time_dim),
            ConvBlock(chs[-1], chs[-1], time_dim)])

        # ---- 解码器：同级 skip 拼接 -> 两个 block -> 级间上采样（通道降到下一级） ----
        rev = list(reversed(chs))                                    # 解码端通道序列（瓶颈 -> 入口）
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i, ch in enumerate(rev):
            self.decoders.append(nn.ModuleList([
                ConvBlock(2 * ch, ch, time_dim),                    # 同级 skip 拼接：2ch -> ch
                ConvBlock(ch, ch, time_dim)]))
            if i < len(rev) - 1:                                   # 级间上采样并降到下一级通道
                self.ups.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    nn.Conv2d(ch, rev[i + 1], 3, padding=1)))

        # ---- 输出头 ----
        self.final_conv = nn.Conv2d(chs[0], out_channels, 3, padding=1)

    def forward(self, z: torch.Tensor, t: torch.Tensor, x: torch.Tensor,
                aug: torch.Tensor = None) -> torch.Tensor:          # [增广] aug: (B, aug_dim)，默认 None
        temb_in = t
        if temb_in.ndim == 1:
            temb_in = temb_in[:, None]
        if temb_in.shape[1] == 1:                                   # 1 通道 t 补零到 2
            temb_in = torch.cat([temb_in, torch.zeros_like(temb_in)], dim=1)
        temb = self.time_mlp(self.pos(temb_in))                     # (B, time_dim)
        if aug is not None:                                         # [增广] 条件向量叠加进时间嵌入
            temb = temb + self.aug_mlp(aug)

        h = self.init_conv(torch.cat([z, x], dim=1))
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            h = encoder[0](h, temb)
            h = encoder[1](h, temb)
            skips.append(h)
            h = down(h)
        h = self.middle[0](h, temb)
        h = self.middle[1](h, temb)
        for i, (decoder, skip) in enumerate(zip(self.decoders, reversed(skips))):
            h = decoder[0](torch.cat([h, skip], dim=1), temb)   # 先与同级 skip 拼接（同分辨率）
            h = decoder[1](h, temb)
            if i < len(self.decoders) - 1:                      # 再向上进入下一级
                h = self.ups[i](h)
        return self.final_conv(h)


# ============================================================
# 自检：一次前向，打印形状与参数量
# ============================================================
if __name__ == '__main__':
    net = Unet2D()
    z, x = torch.randn(2, 3, 256, 256), torch.randn(2, 3, 256, 256)
    for t in (torch.rand(2, 1), torch.rand(2, 2)):                  # BDF/RF(1ch) 与 MF(2ch)
        out = net(z, t, x)
        print(f't={tuple(t.shape)} -> out={tuple(out.shape)}')
    print(f'params: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M')

    # [增广] aug_dim>0 前向（EDM AugmentPipe 条件向量路径）
    net_aug = Unet2D(aug_dim=8)
    out_aug = net_aug(z, torch.rand(2, 1), x, aug=torch.randn(2, 8))
    n_aug = sum(p.numel() for p in net_aug.parameters())
    n_plain = sum(p.numel() for p in net.parameters())
    print(f'aug path out={tuple(out_aug.shape)} | 参数增量: {(n_aug - n_plain) / 1e3:.1f}K')