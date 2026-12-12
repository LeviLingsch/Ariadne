"""
3D Encoder/Decoder mirroring `Phaedra/model/building_blocks/blocks/encoder_decoder.py`
but using `nn.Conv3d` and `nn.GroupNorm` over (D, H, W).

Key generalization: `down_factor` (per-level integer) sets the stride/upsample
factor of each downsample stage. The original Phaedra used 2 implicitly; here
we allow 2, 3, or 4 to match the requested 2x2x2 / 3x3x3 / 4x4x4 experiments.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def nonlinearity(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.float16:
        x = torch.clamp(x, -10, 10)
    return x * torch.sigmoid(x)  # SiLU/Swish


def Normalize(in_channels: int, max_groups: int = 32) -> nn.GroupNorm:
    """GroupNorm that gracefully falls back to fewer groups for small channel counts."""
    groups = math.gcd(max_groups, in_channels)
    if groups == 0:
        groups = 1
    return nn.GroupNorm(num_groups=groups, num_channels=in_channels, eps=1e-6, affine=True)


# ──────────────────────────────────────────────────────────────────────────────
# Up / Down sampling at an arbitrary integer factor
# ──────────────────────────────────────────────────────────────────────────────
class Upsample3D(nn.Module):
    """Nearest-neighbour upsample by `factor` followed by an optional 3×3×3 conv."""

    def __init__(self, in_channels: int, factor: int, with_conv: bool = True):
        super().__init__()
        self.factor = factor
        self.with_conv = with_conv
        if with_conv:
            self.conv = nn.Conv3d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=float(self.factor), mode="nearest")
        if self.with_conv:
            x = self.conv(x)
        return x


class AdaptiveGroupNorm3d(nn.Module):
    """GroupNorm whose scale/shift are predicted from the quantized latent
    (MagViT-v2's decoder conditioning).

        h = GroupNorm_no_affine(x) * (1 + gamma(z)) + beta(z)

    The latent lives at the bottleneck grid while the block runs at a higher
    resolution, so z is trilinearly upsampled to the block's spatial size.
    That keeps the conditioning spatially local, which matters for volumetric
    fields — a global-pooled vector would give only per-channel scalars and
    throw away where in the volume the structure is.

    gamma/beta are zero-initialised so the module starts as an exact identity
    (1 + 0 = 1, shift 0); the network is unchanged at step 0 and learns the
    conditioning from there.
    """

    def __init__(self, num_channels: int, z_channels: int, max_groups: int = 32):
        super().__init__()
        groups = math.gcd(max_groups, num_channels) or 1
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=num_channels,
                                 eps=1e-6, affine=False)
        self.to_gamma = nn.Conv3d(z_channels, num_channels, kernel_size=1)
        self.to_beta = nn.Conv3d(z_channels, num_channels, kernel_size=1)
        nn.init.zeros_(self.to_gamma.weight); nn.init.zeros_(self.to_gamma.bias)
        nn.init.zeros_(self.to_beta.weight);  nn.init.zeros_(self.to_beta.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        if z.shape[-3:] != x.shape[-3:]:
            z = F.interpolate(z, size=x.shape[-3:], mode="trilinear", align_corners=False)
        return h * (1.0 + self.to_gamma(z)) + self.to_beta(z)


def icnr_init_3d_(weight: torch.Tensor, factor: int,
                  initializer=nn.init.kaiming_normal_) -> None:
    """ICNR (Aitken et al. 2017) for a 3D sub-pixel conv.

    A depth-to-space layer splits its C*f^3 output channels into f^3 sub-kernels,
    one per sub-voxel offset. Initialised independently those sub-kernels differ,
    so the very first forward pass already carries a checkerboard. ICNR fixes it
    by initialising ONE sub-kernel and replicating it across all f^3 offsets, so
    the layer starts as exact nearest-neighbour upsampling.

    The replication must match the rearrange convention "b (c fd fh fw) ...":
    channel index = c*f^3 + s, so the f^3 offsets for a given c are CONSECUTIVE
    -> repeat_interleave along dim 0 (not repeat/tile).
    """
    out_ch, in_ch, kd, kh, kw = weight.shape
    r3 = factor ** 3
    assert out_ch % r3 == 0, f"out_channels {out_ch} not divisible by factor^3 {r3}"
    sub = torch.empty(out_ch // r3, in_ch, kd, kh, kw,
                      device=weight.device, dtype=weight.dtype)
    initializer(sub)
    with torch.no_grad():
        weight.copy_(sub.repeat_interleave(r3, dim=0))


class DepthToSpaceUpsample3D(nn.Module):
    """Sub-pixel (depth-to-space) upsampling: Conv3d to C*f^3 channels, then
    fold those channels into space. Replaces nearest-interpolate + conv.

    torch has no PixelShuffle3d, so the fold is done explicitly. Channel
    decomposition is (c, fd, fh, fw) with fw fastest — consistent with the
    ICNR replication above.
    """

    def __init__(self, in_channels: int, factor: int, out_channels: int | None = None,
                 kernel_size: int = 3, icnr: bool = True):
        super().__init__()
        self.factor = factor
        self.out_channels = in_channels if out_channels is None else out_channels
        self.conv = nn.Conv3d(in_channels, self.out_channels * factor ** 3,
                              kernel_size=kernel_size, stride=1,
                              padding=kernel_size // 2)
        if icnr:
            icnr_init_3d_(self.conv.weight, factor)
            nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        f, (b, c, d, h, w) = self.factor, x.shape
        x = x.view(b, c // f ** 3, f, f, f, d, h, w)
        # (b, c, fd, fh, fw, d, h, w) -> (b, c, d, fd, h, fh, w, fw)
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(b, c // f ** 3, d * f, h * f, w * f)


class Downsample3D(nn.Module):
    """Stride-`factor` 3×3×3 conv (kernel-3 keeps a small receptive field)."""

    def __init__(self, in_channels: int, factor: int, with_conv: bool = True):
        super().__init__()
        self.factor = factor
        self.with_conv = with_conv
        if with_conv:
            # kernel=3, stride=factor, padding=1. The encoder ensures input is
            # divisible by `factor` (see AE wrapper which pads externally).
            self.conv = nn.Conv3d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=factor,
                padding=1,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.with_conv:
            return self.conv(x)
        return F.avg_pool3d(x, kernel_size=self.factor, stride=self.factor)


# ──────────────────────────────────────────────────────────────────────────────
# Resnet / Attention blocks
# ──────────────────────────────────────────────────────────────────────────────
class ResnetBlock3D(nn.Module):
    def __init__(self, *, in_channels: int, out_channels: int | None = None,
                 conv_shortcut: bool = False, dropout: float, temb_channels: int = 0,
                 z_channels: int = 0):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.z_channels = z_channels
        self.norm1 = (AdaptiveGroupNorm3d(in_channels, z_channels)
                      if z_channels else Normalize(in_channels))
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)

        if temb_channels > 0:
            self.temb_proj = nn.Linear(temb_channels, out_channels)

        self.norm2 = (AdaptiveGroupNorm3d(out_channels, z_channels)
                      if z_channels else Normalize(out_channels))
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels != out_channels:
            if conv_shortcut:
                self.conv_shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
            else:
                self.nin_shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, temb=None, z_cond=None) -> torch.Tensor:
        h = self.norm1(x, z_cond) if self.z_channels else self.norm1(x)
        h = nonlinearity(h)
        h = self.conv1(h)

        if temb is not None:
            h = h + self.temb_proj(nonlinearity(temb))[:, :, None, None, None]

        h = self.norm2(h, z_cond) if self.z_channels else self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x + h


class AttnBlock3D(nn.Module):
    """1×1×1 self-attention over the flattened (D·H·W) sequence."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.norm = Normalize(in_channels)
        self.q = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.k = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.v = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.proj_out = nn.Conv3d(in_channels, in_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_ = self.norm(x)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        b, c, d, hh, w = q.shape
        n = d * hh * w
        # .contiguous(): the fused SDPA kernels (flash / memory-efficient) need a unit-stride last dim.
        # Without it torch silently falls back to the math backend, which materialises the full
        # n x n attention matrix (n = 32^3 at the conv-2x bottleneck: ~4 GB per head in fp32).
        q = q.reshape(b, c, n).permute(0, 2, 1).contiguous().unsqueeze(1)  # (b, 1, n, c)
        k = k.reshape(b, c, n).permute(0, 2, 1).contiguous().unsqueeze(1)
        v = v.reshape(b, c, n).permute(0, 2, 1).contiguous().unsqueeze(1)

        h_ = F.scaled_dot_product_attention(q, k, v)  # (b, 1, n, c)
        h_ = h_.squeeze(1).permute(0, 2, 1).reshape(b, c, d, hh, w)
        h_ = self.proj_out(h_)
        return x + h_


# ──────────────────────────────────────────────────────────────────────────────
# Encoder / Decoder
# ──────────────────────────────────────────────────────────────────────────────
class Encoder3D(nn.Module):
    """
    3D Encoder following the Phaedra 2D pattern, generalized so each level can
    downsample by an arbitrary integer factor.

    Args
    ----
    ch:                  base channel count.
    ch_mult:             channel multipliers per level, e.g. [1, 2].
    down_factors:        per-stage downsample factor. Length = len(ch_mult)-1.
                         (If a single int is given, it is broadcast.)
    num_res_blocks:      ResnetBlocks per level.
    attn_resolutions:    spatial resolutions (cubical edge size) at which to apply
                         attention. The model tracks the *isotropic* current res
                         for parity with the 2D code.
    dropout:             dropout in ResnetBlocks.
    in_channels:         input channels (1 per field for per-field tokenization).
    resolution:          input spatial edge length (after any external padding).
    z_channels:          bottleneck channels (= FSQ embedding dim).
    """

    def __init__(
        self,
        *,
        ch: int,
        ch_mult,
        down_factors,
        num_res_blocks: int,
        attn_resolutions,
        dropout: float = 0.0,
        in_channels: int,
        resolution: int,
        z_channels: int,
        double_z: bool = False,
        resamp_with_conv: bool = True,
        **ignore_kwargs,
    ):
        super().__init__()
        self.ch = ch
        self.temb_ch = 0
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        # Normalize down_factors to a list of length (num_resolutions - 1)
        if isinstance(down_factors, int):
            down_factors = [down_factors] * (self.num_resolutions - 1)
        assert len(down_factors) == self.num_resolutions - 1, (
            f"down_factors length {len(down_factors)} must be num_resolutions-1 ="
            f" {self.num_resolutions - 1}"
        )
        self.down_factors = list(down_factors)

        # initial conv
        self.conv_in = nn.Conv3d(in_channels, ch, kernel_size=3, padding=1)

        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        self.down = nn.ModuleList()
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks):
                block.append(
                    ResnetBlock3D(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout,
                    )
                )
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock3D(block_in))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                df = self.down_factors[i_level]
                down.downsample = Downsample3D(block_in, factor=df, with_conv=resamp_with_conv)
                curr_res = curr_res // df
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock3D(in_channels=block_in, out_channels=block_in,
                                         temb_channels=self.temb_ch, dropout=dropout)
        self.mid.attn_1 = AttnBlock3D(block_in)
        self.mid.block_2 = ResnetBlock3D(in_channels=block_in, out_channels=block_in,
                                         temb_channels=self.temb_ch, dropout=dropout)

        # output
        self.norm_out = Normalize(block_in)
        out_ch = 2 * z_channels if double_z else z_channels
        self.conv_out = nn.Conv3d(block_in, out_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        temb = None
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))
        h = hs[-1]
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)
        h = self.norm_out(h)
        h = nonlinearity(h)
        return self.conv_out(h)


class Decoder3D(nn.Module):
    """Decoder mirror of Encoder3D."""

    def __init__(
        self,
        *,
        ch: int,
        out_ch: int,
        ch_mult,
        up_factors,
        num_res_blocks: int,
        attn_resolutions,
        dropout: float = 0.0,
        in_channels: int,
        resolution: int,
        z_channels: int,
        resamp_with_conv: bool = True,
        give_pre_end: bool = False,
        upsample_mode: str = "nearest",      # "nearest" | "depth_to_space"
        adaptive_norm: bool = False,         # MagViT-v2 latent-conditioned GroupNorm
        **ignore_kwargs,
    ):
        super().__init__()
        self.ch = ch
        self.temb_ch = 0
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        self.give_pre_end = give_pre_end

        if isinstance(up_factors, int):
            up_factors = [up_factors] * (self.num_resolutions - 1)
        assert len(up_factors) == self.num_resolutions - 1, (
            f"up_factors length {len(up_factors)} must be num_resolutions-1 ="
            f" {self.num_resolutions - 1}"
        )
        # The decoder mirrors the encoder: when iterating from coarsest level to
        # finest, the upsample factor at level i (0-indexed from finest) should
        # match the encoder's downsample at the same level.
        self.up_factors = list(up_factors)
        self.upsample_mode = upsample_mode
        # z_ch != 0 switches every decoder ResnetBlock's norms to AdaptiveGroupNorm3d
        self.adaptive_norm = bool(adaptive_norm)
        _zc = z_channels if self.adaptive_norm else 0

        block_in = ch * ch_mult[self.num_resolutions - 1]

        # Compute bottleneck resolution by reducing through encoder's downsamples
        curr_res = resolution
        for df in self.up_factors:
            curr_res = curr_res // df

        # z → block_in
        self.conv_in = nn.Conv3d(z_channels, block_in, kernel_size=3, padding=1)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock3D(in_channels=block_in, out_channels=block_in,
                                         temb_channels=self.temb_ch, dropout=dropout, z_channels=_zc)
        self.mid.attn_1 = AttnBlock3D(block_in)
        self.mid.block_2 = ResnetBlock3D(in_channels=block_in, out_channels=block_in,
                                         temb_channels=self.temb_ch, dropout=dropout, z_channels=_zc)

        # upsampling
        self.up = nn.ModuleList()
        # We will iterate from coarsest (highest i_level) to finest (i_level=0)
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks + 1):
                block.append(
                    ResnetBlock3D(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout,
                        z_channels=_zc,
                    )
                )
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock3D(block_in))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                # up_factors is indexed like encoder.down_factors: index 0 ↔ between level 0 and 1.
                uf = self.up_factors[i_level - 1]
                if self.upsample_mode == "depth_to_space":
                    up.upsample = DepthToSpaceUpsample3D(block_in, factor=uf)
                else:
                    up.upsample = Upsample3D(block_in, factor=uf, with_conv=resamp_with_conv)
                curr_res = curr_res * uf
            self.up.insert(0, up)

        self.norm_out = (AdaptiveGroupNorm3d(block_in, z_channels)
                         if self.adaptive_norm else Normalize(block_in))
        self.conv_out = nn.Conv3d(block_in, out_ch, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        temb = None
        # The quantized latent doubles as the conditioning signal for every
        # AdaptiveGroupNorm3d in the decoder (MagViT-v2). Each norm upsamples
        # it to its own resolution; z itself stays at the bottleneck grid.
        z_cond = z if self.adaptive_norm else None

        h = self.conv_in(z)
        h = self.mid.block_1(h, temb, z_cond)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb, z_cond)

        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](h, temb, z_cond)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        if self.give_pre_end:
            return h
        h = self.norm_out(h, z_cond) if self.adaptive_norm else self.norm_out(h)
        h = nonlinearity(h)
        return self.conv_out(h)
