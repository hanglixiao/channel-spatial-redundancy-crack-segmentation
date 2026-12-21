"""
Ghost module enhanced U-Net
===========================

Original paper: Han K., Wang Y., Tian Q., Guo J., Xu C., Xu C. GhostNet: More Features from Cheap
Operations. CVPR, 2020.

Core idea:
  The feature maps output by ordinary convolutions contain many similar (redundant) "ghost" features. The Ghost
  module first uses a small number of ordinary convolutions to generate intrinsic features (primary), then derives
  the remaining features from them with cheap channel-wise (depthwise) convolutions; concatenating both gives the
  complete output, obtaining the same number of channels with fewer parameters and less computation.

How it is integrated in this project (module enhancement methods, Section 4.4.1 of the paper):
  - encode_layer1 keeps the standard U-Net convolution block (the input has only 3 channels; not replaced);
  - encode_layer2..4 and the bottleneck replace the original "two 3×3 convolutions" with a GhostBlock;
    in each GhostConv2d the primary is a 1×1 convolution (kernel_size defaults to 1) and the cheap operation is a dw_size×dw_size depthwise convolution;
  - The decoder keeps the standard U-Net convolution blocks;
  - No auxiliary loss is introduced; training uses only the segmentation loss (enh_ghost.USE_COR = False);
  - ghost_ratio = 2 and ghost_dw_size = 3 in the 4.4.1 experiments.
"""
import torch
import torch.nn as nn

class GhostConv2d(nn.Module):
    """
    Ghost convolution: primary convolution + features derived by a cheap depthwise convolution, concatenated and truncated to oup channels.

    Unlike the Ghost module of the original paper, this implementation has no BN and ReLU inside the primary / cheap
    branches; BN and ReLU are added uniformly by the outer GhostBlock.

    Args:
        inp: number of input channels.
        oup: number of output channels.
        kernel_size: kernel size of the primary convolution (default 1, i.e. a 1×1 convolution).
        ratio: expansion ratio s; intrinsic channels = oup // s, derived channels = intrinsic channels × (s − 1).
        dw_size: kernel size of the cheap depthwise convolution.
        stride: stride of the primary convolution.
    """
    def __init__(self, inp, oup, kernel_size=1, ratio=2, dw_size=3, stride=1):
        super(GhostConv2d, self).__init__()
        self.oup = oup
        init_channels = oup // ratio                  # Intrinsic feature channels m = oup / s
        new_channels = init_channels * (ratio - 1)    # Channels derived by the cheap operation m·(s−1)

        self.primary_conv = nn.Sequential(
            nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size // 2)
        )

        # groups=init_channels: each intrinsic channel is convolved depthwise independently, deriving (ratio-1) ghost channels
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2, groups=init_channels)
        )

    def forward(self, x):
        """
        Args:
            x: [B, inp, H, W].

        Returns:
            [B, oup, H/stride, W/stride].
        """
        x1 = self.primary_conv(x)          # Intrinsic features [B, m, H, W]
        x2 = self.cheap_operation(x1)      # Ghost features [B, m·(s−1), H, W]
        out = torch.cat([x1, x2], dim=1)   # [B, m·s, H, W]
        return out[:, :self.oup, :, :]     # Keep the first oup channels -> [B, oup, H, W]

class GhostBlock(nn.Module):
    """
    Encoder block that replaces the two 3×3 convolutions of U-Net with two GhostConv2d:
    GhostConv-BN-ReLU-GhostConv-BN-ReLU.

    Args:
        in_channels / out_channels: number of input / output channels.
        ratio / dw_size: GhostConv2d hyperparameters.
    """
    def __init__(self, in_channels, out_channels, ratio=2, dw_size=3):
        super(GhostBlock, self).__init__()
        self.block = nn.Sequential(
            GhostConv2d(in_channels, out_channels, ratio=ratio, dw_size=dw_size),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            GhostConv2d(out_channels, out_channels, ratio=ratio, dw_size=dw_size),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        """[B, C_in, H, W] -> [B, C_out, H, W]."""
        return self.block(x)

class UNetBlock(nn.Module):
    """
    Standard U-Net convolution block (used by encode_layer1 and the decoder).

    Args:
        in_channels / out_channels: number of input / output channels.
        reduction: unused; only keeps the signature consistent.
    """
    def __init__(self, in_channels, out_channels, reduction=16):
        super(UNetBlock, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """[B, C_in, H, W] -> [B, C_out, H, W]."""
        x = self.conv_block(x)
        return x

class UNetModel(nn.Module):
    """
    U-Net using GhostBlock in encoder stages 2-5.

    Args:
        in_channels: number of input image channels.
        out_channels: number of output classes (1 for binary segmentation).
        init_features: channels f of the first stage.
        ghost_ratio: Ghost expansion ratio s (clipped to ≥2).
        ghost_dw_size: kernel size of the cheap depthwise convolution.
        **_ignored: hyperparameters of other enhancement methods, ignored.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        init_features: int = 32,
        ghost_ratio: int = 2,
        ghost_dw_size: int = 3,
        **_ignored,
    ):
        super(UNetModel, self).__init__()
        ghost_ratio = max(2, int(ghost_ratio))
        ghost_dw_size = int(ghost_dw_size)
        self.enh_hparams = {
            "ghost_ratio": ghost_ratio,
            "ghost_dw_size": ghost_dw_size,
        }  # Record the hyperparameters actually used, for saving in the log

        features = init_features
        gkw = dict(ratio=ghost_ratio, dw_size=ghost_dw_size)

        # --- Encoder (Downsampling): standard convolutions in stage 1, GhostBlock in stages 2-5 ---
        self.encode_layer1 = UNetBlock(in_channels, features)
        self.encode_layer2 = GhostBlock(features, features * 2, **gkw)
        self.encode_layer3 = GhostBlock(features * 2, features * 4, **gkw)
        self.encode_layer4 = GhostBlock(features * 4, features * 8, **gkw)
        self.encode_decode_layer = GhostBlock(features * 8, features * 16, **gkw)  # Bottleneck

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Decoder (Upsampling and Concatenation): standard U-Net blocks ---
        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decode_layer4 = UNetBlock(features * 16, features * 8)  # (features*8 + features*8) = features*16

        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decode_layer3 = UNetBlock(features * 8, features * 4)  # (features*4 + features*4) = features*8

        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decode_layer2 = UNetBlock(features * 4, features * 2)  # (features*2 + features*2) = features*4

        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decode_layer1 = UNetBlock(features * 2, features)  # (features + features) = features*2

        # Output layer; adapters.patch_out_activation replaces it with a 1×1 convolution + Sigmoid/Softmax
        self.out_layer = nn.Sequential(
            nn.Conv2d(features, out_channels, kernel_size=1, padding=0, stride=1),
            nn.Sigmoid()  # For binary segmentation; outputs a probability map in [0, 1]
            # If nn.BCEWithLogitsLoss is used, this Sigmoid is not needed
        )

    def forward(self, x, inference=False):
        """
        Args:
            x: input image [N, in_channels, H, W]; H and W must be divisible by 16.
            inference: unused (this model has no auxiliary branch).

        Returns:
            Segmentation probability map [N, out_channels, H, W].
        """
        # --- Encoder path ---
        enc1 = self.encode_layer1(x)  # (N, features, H, W)
        p1 = self.pool(enc1)  # (N, features, H/2, W/2)

        enc2 = self.encode_layer2(p1)  # (N, features*2, H/2, W/2)
        p2 = self.pool(enc2)  # (N, features*2, H/4, W/4)

        enc3 = self.encode_layer3(p2)  # (N, features*4, H/4, W/4)
        p3 = self.pool(enc3)  # (N, features*4, H/8, W/8)

        enc4 = self.encode_layer4(p3)  # (N, features*8, H/8, W/8)
        p4 = self.pool(enc4)  # (N, features*8, H/16, W/16)

        bottleneck = self.encode_decode_layer(p4)  # (N, features*16, H/16, W/16)

        # --- Decoder path ---
        dec4 = self.upconv4(bottleneck)  # (N, features*8, H/8, W/8)
        dec4 = torch.cat((dec4, enc4), dim=1)  # (N, features*16, H/8, W/8)
        dec4 = self.decode_layer4(dec4)  # (N, features*8, H/8, W/8)

        dec3 = self.upconv3(dec4)  # (N, features*4, H/4, W/4)
        dec3 = torch.cat((dec3, enc3), dim=1)  # (N, features*8, H/4, W/4)
        dec3 = self.decode_layer3(dec3)  # (N, features*4, H/4, W/4)

        dec2 = self.upconv2(dec3)  # (N, features*2, H/2, W/2)
        dec2 = torch.cat((dec2, enc2), dim=1)  # (N, features*4, H/2, W/2)
        dec2 = self.decode_layer2(dec2)  # (N, features*2, H/2, W/2)

        dec1 = self.upconv1(dec2)  # (N, features, H, W)
        dec1 = torch.cat((dec1, enc1), dim=1)  # (N, features*2, H, W)
        dec1 = self.decode_layer1(dec1)  # (N, features, H, W)

        # --- Segmentation output ---
        segmentation_output = self.out_layer(dec1)  # (N, out_channels, H, W)

        return segmentation_output  # Only the segmentation output is returned in both training and inference
