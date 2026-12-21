# -*- coding: utf-8 -*-
"""Swin-UNet: U-shaped pure-Transformer encoder-decoder segmentation network.

Reference:
    Cao H., Wang Y., Chen J., Jiang D., Zhang X., Tian Q., Wang M., 2022.
    Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation.
The encoder/decoder blocks of Swin-Unet reuse the window attention and shifted-window attention (W-MSA / SW-MSA) of Swin Transformer.

Key points of the structure:
    1. PatchEmbed: patch_size x patch_size convolution splits the image into patches and linearly embeds them, giving a token grid at 1/4 resolution;
    2. Encoder: 4 BasicLayers, each with several Swin Transformer Blocks (alternating W-MSA and SW-MSA,
       i.e. plain window attention and shifted-window attention); the first 3 layers end with PatchMerging,
       which downsamples by 2 and doubles the channels;
    3. Decoder: 3 BasicLayerUps, each first upsampling by 2 and then applying Swin Blocks, fused with the encoder
       features of the same resolution via skip connections; finally a 4x upsampling back to the original
       resolution and a convolution outputs the classes.
    Differences from the original Swin-Unet: the PatchExpand (pixel-shuffle upsampling) of the decoder is replaced by
    "bilinear interpolation + convolutional refinement" (SmoothUpsample2x / ProgressiveUpsample), skip fusion uses
    convolutions (SkipFusionConv) instead of a Linear projection, and a 3x3 convolutional refinement head is added
    before the output.

    Tensor layout convention: inside Swin Blocks and between layers the channels-last layout [B, H, W, C] (BHWC) is used;
    only convolution-related modules temporarily convert to [B, C, H, W] internally.

Role in this project:
    One of the Baseline networks used in Section 4.3.2 of the paper, "Applicability to different
    network architectures" (registry key "swinunet", by default Tiny variant, img_size=256, patch_size=4,
    window_size=8). The CS redundancy constraint version, forward_swinunet in
    cor_core/models/backbone_cor_forward.py, replicates the forward pass of this file:
    it takes 5 features, the PatchEmbed output + the outputs of the 4 BasicLayers (BHWC converted to BCHW), to compute
    channel/spatial redundancy, and applies Dropout2d after the deepest stage; this file only provides the
    original network structure.

Input / output:
    Input  x:   [B, in_features, img_size, img_size] (PatchEmbed fixes the token grid according to img_size,
               so the input resolution must match the img_size used at construction)
    Output out: [B, out_features, H, W], un-activated logits
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from typing import Tuple, List


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition a feature map into non-overlapping windows.

    Args:
        x:           [B, H, W, C]; H and W must be integer multiples of window_size
        window_size: window side length M

    Returns:
        [B * (H/M) * (W/M), M, M, C]
    """
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)


def _window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
    """
    Inverse of _window_partition: stitch the windows back into a full feature map.

    Args:
        windows:     [B * (h/M) * (w/M), M, M, C]
        window_size: window side length M
        h, w:        height and width of the target feature map

    Returns:
        [B, h, w, C]
    """
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class Mlp(nn.Module):
    """
    Transformer feed-forward network: Linear -> GELU -> Dropout -> Linear -> Dropout.

    Args:
        dim:        input/output dimension
        hidden_dim: hidden dimension
        drop:       dropout probability

    Shape: [..., dim] -> [..., dim]
    """
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[..., dim] -> [..., dim]"""
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class WindowAttention(nn.Module):
    """
    Window-based multi-head self-attention (W-MSA) with relative position bias.

    Args:
        dim:         number of token channels C
        window_size: window side length M; each window contains N = M*M tokens
        num_heads:   number of attention heads
        qkv_bias:    whether the qkv linear layer has a bias
        attn_drop:   dropout on the attention weights
        proj_drop:   dropout on the output projection
    """
    def __init__(self, dim: int, window_size: int, num_heads: int, qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias table: the relative coordinate of two tokens on each axis takes values in [-(M-1), M-1], (2M-1)^2 combinations in total, one set of biases per head
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        # Precompute the index in the bias table of the relative position of any two tokens in a window, shape [N, N]
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))   # [2, M, M]
        coords_flatten = torch.flatten(coords, 1)                                 # [2, N]
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # [2, N, N]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()           # [N, N, 2]
        # Shift to the non-negative range and flatten in row-major order into a 1-D index
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)                          # [N, N]
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x:    [B_, N, C], B_ = batch size x number of windows
            mask: [nW, N, N] shifted-window attention mask (0 or -100); None means no masking

        Returns:
            [B_, N, C]
        """
        b_, n, c = x.shape
        # [B_, N, C] -> [B_, N, 3C] -> [3, B_, heads, N, C/heads]
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)          # [B_, heads, N, N]

        # Look up the relative position bias: [N*N, heads] -> [N, N, heads] -> [heads, N, N]
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(self.window_size * self.window_size, self.window_size * self.window_size, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            # Broadcast the mask per window: [B, nW, heads, N, N] + [1, nW, 1, N, N]
            n_w = mask.shape[0]
            attn = attn.view(b_ // n_w, n_w, self.num_heads, n, n)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)   # [B_, heads, N, C/heads] -> [B_, N, C]
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    """
    Swin Transformer Block: LN -> (S)W-MSA -> residual -> LN -> MLP -> residual.

    With shift_size = 0 it is plain window attention (W-MSA); with shift_size > 0 the feature map is first cyclically
    shifted and then window attention is applied (SW-MSA), so that information is exchanged between adjacent windows.
    When H and W are not integer multiples of the window size, zeros are padded on the right/bottom.

    Args:
        dim:         number of channels C
        num_heads:   number of attention heads
        window_size: window side length M
        shift_size:  cyclic shift step (usually 0 or M//2)
        mlp_ratio:   MLP hidden dimension / C
        qkv_bias:    whether qkv has a bias
        drop:        dropout of the projection and the MLP
        attn_drop:   dropout on the attention weights

    Shape: [B, H, W, C] -> [B, H, W, C]
    """
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads, qkv_bias, attn_drop, drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> [B, H, W, C]"""
        b, h, w, c = x.shape
        shortcut = x
        x = self.norm1(x)

        # Zero-pad on the right and bottom to integer multiples of the window: [B, H, W, C] -> [B, Hp, Wp, C]
        pad_l = pad_t = 0
        pad_r = (self.window_size - w % self.window_size) % self.window_size
        pad_b = (self.window_size - h % self.window_size) % self.window_size
        if pad_r or pad_b:
            x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, hp, wp, _ = x.shape

        # SW-MSA: cyclic shift towards the top-left, and build a mask that prevents originally non-adjacent regions from attending to each other
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = self._build_attn_mask(hp, wp, x.device, x.dtype)
        else:
            shifted_x = x
            attn_mask = None

        # Partition into windows -> attention within windows -> stitch back
        x_windows = _window_partition(shifted_x, self.window_size)                 # [B*nW, M, M, C]
        x_windows = x_windows.view(-1, self.window_size * self.window_size, c)     # [B*nW, N, C]
        attn_windows = self.attn(x_windows, mask=attn_mask)                        # [B*nW, N, C]
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
        shifted_x = _window_reverse(attn_windows, self.window_size, hp, wp)        # [B, Hp, Wp, C]

        # Reverse shift to restore the positions
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        # Remove the zero-padded region: [B, Hp, Wp, C] -> [B, H, W, C]
        if pad_r or pad_b:
            x = x[:, :h, :w, :].contiguous()

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x

    def _build_attn_mask(self, h: int, w: int, device, dtype) -> torch.Tensor:
        """
        Build the shifted-window attention mask.

        The feature map is divided into numbered regions; token pairs with different numbers within the same window are
        filled with -100 (approximately 0 after softmax), and pairs with the same number with 0. Note: here each dimension
        is divided into only 2 regions by slice(0, -M) and slice(-M, None) (4 numbers in total), whereas the official Swin
        implementation divides each dimension into 3 regions (with an additional boundary at -shift_size).

        Args:
            h, w:   height and width of the padded feature map (integer multiples of the window)
            device: device of the mask
            dtype:  data type of the mask

        Returns:
            [nW, N, N], nW = (h/M)*(w/M), N = M*M
        """
        img_mask = torch.zeros((1, h, w, 1), device=device, dtype=dtype)
        cnt = 0
        for i in (slice(0, -self.window_size), slice(-self.window_size, None)):
            for j in (slice(0, -self.window_size), slice(-self.window_size, None)):
                img_mask[:, i, j, :] = cnt
                cnt += 1
        mask_windows = _window_partition(img_mask, self.window_size)               # [nW, M, M, 1]
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)  # [nW, N]
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)          # [nW, N, N]
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, 0.0)
        return attn_mask


class PatchMerging(nn.Module):
    """
    Patch Merging downsampling: the 4 tokens of each 2x2 neighbourhood are concatenated along the channel dimension, followed by LayerNorm and a linear reduction to 2C.

    Args:
        dim: number of input channels C

    Shape: [B, H, W, C] -> [B, ceil(H/2), ceil(W/2), 2C] (zero-padded first when H or W is odd)
    """
    def __init__(self, dim: int):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> [B, H/2, W/2, 2C]"""
        b, h, w, c = x.shape
        pad_input = (h % 2 == 1) or (w % 2 == 1)
        if pad_input:
            x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
        # Strided sampling at the four phases, each [B, H/2, W/2, C]
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)    # -> [B, H/2, W/2, 4C]
        x = self.norm(x)
        x = self.reduction(x)                  # -> [B, H/2, W/2, 2C]
        return x


class SmoothUpsample2x(nn.Module):
    """Bilinear interpolation + double-convolution refinement, replacing the pixel-shuffle upsampling of PatchExpand.

    First a 1x1 convolution halves the channels, then bilinear interpolation enlarges by 2, and finally two Conv3x3-BN-GELU refine the result.

    Args:
        in_dim: number of input channels C (the output has C/2)

    Shape: [B, H, W, C] -> [B, 2H, 2W, C/2]
    """

    def __init__(self, in_dim: int):
        super().__init__()
        out_dim = in_dim // 2
        self.proj = nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=False)
        self.refine = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> [B, 2H, 2W, C/2]"""
        x = x.permute(0, 3, 1, 2).contiguous()     # BHWC -> [B, C, H, W]
        x = self.proj(x)                           # -> [B, C/2, H, W]
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)  # -> [B, C/2, 2H, 2W]
        x = self.refine(x)
        return x.permute(0, 2, 3, 1).contiguous()  # -> [B, 2H, 2W, C/2]


class SmoothUpsample2xKeepDim(nn.Module):
    """Smooth 2× upsampling that keeps the number of channels, used for the final resolution recovery.

    Args:
        dim: number of channels C

    Shape: [B, H, W, C] -> [B, 2H, 2W, C]
    """

    def __init__(self, dim: int):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> [B, 2H, 2W, C]"""
        x = x.permute(0, 3, 1, 2).contiguous()
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.refine(x)
        return x.permute(0, 2, 3, 1).contiguous()


class ProgressiveUpsample(nn.Module):
    """Staged 2× upsampling, replacing the one-shot 4× PatchExpand.

    Args:
        dim:    number of channels C (unchanged)
        stages: number of 2x upsamplings; the total factor is 2^stages

    Shape: [B, H, W, C] -> [B, H*2^stages, W*2^stages, C]
    """

    def __init__(self, dim: int, stages: int = 2):
        super().__init__()
        self.stages = nn.ModuleList([SmoothUpsample2xKeepDim(dim) for _ in range(stages)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Stage-wise 2x upsampling, BHWC layout."""
        for stage in self.stages:
            x = stage(x)
        return x


class SkipFusionConv(nn.Module):
    """Fuses the concatenated skip features with convolutions, replacing the Linear projection.

    Args:
        dim: number of channels C of the decoder feature and of the skip feature (each)

    Shape: x [B, H, W, C] and skip [B, H, W, C] -> [B, H, W, C]
    """

    def __init__(self, dim: int):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:    decoder feature [B, H, W, C]
            skip: encoder feature of the same resolution [B, H, W, C]
        Returns:
            fused feature [B, H, W, C]
        """
        x = torch.cat([x, skip], dim=-1)           # -> [B, H, W, 2C]
        x = x.permute(0, 3, 1, 2).contiguous()     # -> [B, 2C, H, W]
        x = self.fuse(x)                           # -> [B, C, H, W]
        return x.permute(0, 2, 3, 1).contiguous()  # -> [B, H, W, C]


class BasicLayer(nn.Module):
    """
    One encoder stage: depth Swin Blocks (W-MSA at even indices, SW-MSA at odd indices, shift = M//2),
    with an optional downsampling module at the end.

    Args:
        dim:            number of channels C of this stage
        depth:          number of Swin Blocks
        num_heads:      number of attention heads
        window_size:    window side length M
        mlp_ratio:      MLP expansion ratio
        qkv_bias:       whether qkv has a bias
        drop:           dropout
        attn_drop:      attention dropout
        downsample:     downsampling module class (e.g. PatchMerging); None means no downsampling
        use_checkpoint: whether to use gradient checkpointing during training (trading computation for memory)

    Shape: [B, H, W, C] -> [B, H/2, W/2, 2C] with downsampling, otherwise [B, H, W, C]
    """
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        downsample=None,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
            )
            for i in range(depth)
        ])
        self.downsample = downsample(dim) if downsample is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> [B, H/2, W/2, 2C] (with downsampling) or [B, H, W, C]"""
        for blk in self.blocks:
            if self.use_checkpoint and x.requires_grad:
                x = checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class BasicLayerUp(nn.Module):
    """
    One decoder stage: first upsampling (channels halved, size x2), then depth Swin Blocks.

    Args:
        dim:            number of input channels C (the Swin Blocks work on C/2 channels)
        depth:          number of Swin Blocks
        num_heads:      number of attention heads
        window_size:    window side length M
        mlp_ratio:      MLP expansion ratio
        qkv_bias:       whether qkv has a bias
        drop:           dropout
        attn_drop:      attention dropout
        upsample:       upsampling module class (e.g. SmoothUpsample2x); None means no upsampling
        use_checkpoint: whether to use gradient checkpointing during training

    Shape: [B, H, W, C] -> [B, 2H, 2W, C/2] (when upsample is SmoothUpsample2x)
    """
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        upsample=None,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.upsample = upsample(dim) if upsample is not None else None
        block_dim = dim // 2
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=block_dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
            )
            for i in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> [B, 2H, 2W, C/2]"""
        if self.upsample is not None:
            x = self.upsample(x)
        for blk in self.blocks:
            if self.use_checkpoint and x.requires_grad:
                x = checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x


class PatchEmbed(nn.Module):
    """
    Image patch embedding: a convolution with kernel = stride = patch_size, followed by LayerNorm.

    Args:
        img_size:   input image side length (determines the size of the output token grid)
        patch_size: patch side length P
        in_ch:      number of input channels
        embed_dim:  embedding dimension C

    Shape: [B, in_ch, img_size, img_size] -> [B, img_size/P, img_size/P, C]
    """
    def __init__(self, img_size: int = 256, patch_size: int = 4, in_ch: int = 3, embed_dim: int = 96):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, in_ch, H, W] -> [B, H/P, W/P, C] (the grid is restored according to the img_size used at construction)"""
        x = self.proj(x)                    # -> [B, C, H/P, W/P]
        x = x.flatten(2).transpose(1, 2)    # -> [B, N, C]
        x = self.norm(x)
        b, _, c = x.shape
        # The grid is restored with the patches_resolution from construction, so the actual input must be img_size x img_size
        h, w = self.patches_resolution
        return x.view(b, h, w, c)


# Preset variants: T (Tiny) and S (Small), differing only in the depth of stage 3
SWIN_UNET_VARIANTS = {
    "T": {
        "embed_dim": 96,
        "depths": (2, 2, 2, 2),
        "num_heads": (3, 6, 12, 24),
    },
    "S": {
        "embed_dim": 96,
        "depths": (2, 2, 18, 2),
        "num_heads": (3, 6, 12, 24),
    },
}


class SwinUNet(nn.Module):
    """
    Swin-UNet main network.

    Args:
        img_size:       input image side length
        in_features:    number of input image channels
        out_features:   number of output classes K
        patch_size:     patch side length P of PatchEmbed
        embed_dim:      number of channels C of the first stage (then 2C, 4C, 8C)
        depths:         number of Swin Blocks of the 4 encoder stages
        num_heads:      number of attention heads of the 4 encoder stages
        window_size:    window side length M
        mlp_ratio:      MLP expansion ratio
        qkv_bias:       whether qkv has a bias
        drop_rate:      dropout
        attn_drop_rate: attention dropout
        use_checkpoint: whether to use gradient checkpointing
    """
    def __init__(
        self,
        img_size: int = 256,
        in_features: int = 3,
        out_features: int = 2,
        patch_size: int = 4,
        embed_dim: int = 96,
        depths: Tuple[int, int, int, int] = (2, 2, 2, 2),
        num_heads: Tuple[int, int, int, int] = (3, 6, 12, 24),
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        # Number of channels of the deepest stage: C * 2^(L-1), 8C for L = 4
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.patch_embed = PatchEmbed(img_size, patch_size, in_features, embed_dim)
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.pos_drop = nn.Dropout(p=drop_rate)

        # Encoder: stage i has C*2^i channels; every stage except the last ends with PatchMerging
        self.layers = nn.ModuleList()
        for i in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2 ** i),
                depth=depths[i],
                num_heads=num_heads[i],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                downsample=PatchMerging if (i < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
            )
            self.layers.append(layer)

        # Decoder: L-1 upsampling stages, input channels 8C -> 4C -> 2C, depths/heads symmetric to the encoder
        self.layers_up = nn.ModuleList()
        self.concat_back_dim = nn.ModuleList()
        for i in range(self.num_layers - 1):
            in_dim = int(embed_dim * 2 ** (self.num_layers - 1 - i))
            layer_up = BasicLayerUp(
                dim=in_dim,
                depth=depths[self.num_layers - 2 - i],
                num_heads=num_heads[self.num_layers - 2 - i],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                upsample=SmoothUpsample2x,
                use_checkpoint=use_checkpoint,
            )
            self.layers_up.append(layer_up)
        # Skip fusion modules: channels 4C, 2C (for L = 4), only used for the 2nd and later decoder stages
        for i in range(self.num_layers - 2):
            dim = int(embed_dim * 2 ** (self.num_layers - 2 - i))
            self.concat_back_dim.append(SkipFusionConv(dim))

        self.norm = nn.LayerNorm(self.num_features)
        self.norm_up = nn.LayerNorm(embed_dim)
        # Recover from 1/P resolution to the original resolution (two 2x stages for P = 4)
        self.up = ProgressiveUpsample(dim=embed_dim, stages=2)
        self.refine_head = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        self.output = nn.Conv2d(embed_dim, out_features, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: input image [B, in_features, H, W], H = W = img_size
        Returns:
            segmentation logits [B, out_features, H, W]
        """
        # Shapes below are annotated for the default 4 stages and patch_size = 4; C = embed_dim, K = out_features
        input_size = x.shape[2:]
        x = self.patch_embed(x)         # [B, C_in, H, W] -> [B, H/4, W/4, C]
        x = self.pos_drop(x)

        # Encoder; x_downsample stores the input of each stage in turn:
        #   [B, H/4, W/4, C], [B, H/8, W/8, 2C], [B, H/16, W/16, 4C], [B, H/32, W/32, 8C]
        x_downsample: List[torch.Tensor] = []
        for layer in self.layers:
            x_downsample.append(x)
            x = layer(x)
        # The stage outputs are in turn [B, H/8, W/8, 2C] -> [B, H/16, W/16, 4C] -> [B, H/32, W/32, 8C] -> [B, H/32, W/32, 8C]

        x = self.norm(x)
        # Decoder:
        #   inx=0: [B, H/32, W/32, 8C] -> upsample -> [B, H/16, W/16, 4C]
        #   inx=1: fuse with x_downsample[2] ([B, H/16, W/16, 4C]) -> upsample -> [B, H/8, W/8, 2C]
        #   inx=2: fuse with x_downsample[1] ([B, H/8, W/8, 2C]) -> upsample -> [B, H/4, W/4, C]
        for inx, layer_up in enumerate(self.layers_up):
            if inx == 0:
                x = layer_up(x)
            else:
                skip = x_downsample[self.num_layers - 1 - inx]
                x = self.concat_back_dim[inx - 1](x, skip)
                x = layer_up(x)

        x = self.norm_up(x)
        x = self.up(x)                          # [B, H/4, W/4, C] -> [B, H, W, C]
        x = x.permute(0, 3, 1, 2).contiguous()  # -> [B, C, H, W]
        x = self.refine_head(x)
        x = self.output(x)                      # -> [B, K, H, W]
        if x.shape[2:] != input_size:
            x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
        return x


class Model(SwinUNet):
    """Unified entry point for the training framework; the variant is selected by variant='T'|'S'.

    Args:
        in_features:  number of input channels
        out_features: number of output classes
        variant:      variant key (case-insensitive), see SWIN_UNET_VARIANTS
        **kwargs:     embed_dim / depths / num_heads, if present, override the variant presets;
                      the rest (img_size, patch_size, window_size, etc.) are passed through to SwinUNet
    """

    def __init__(self, in_features=3, out_features=2, variant="T", **kwargs):
        variant_key = str(variant).upper()
        if variant_key not in SWIN_UNET_VARIANTS:
            raise ValueError(
                f"Unsupported Swin-UNet variant: {variant}, available: {', '.join(SWIN_UNET_VARIANTS.keys())}"
            )
        arch = dict(SWIN_UNET_VARIANTS[variant_key])
        for key in list(arch.keys()):
            if key in kwargs:
                arch[key] = kwargs.pop(key)
        arch.update(kwargs)
        super().__init__(in_features=in_features, out_features=out_features, **arch)
