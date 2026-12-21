"""
CBAM (Convolutional Block Attention Module) enhanced U-Net
==========================================================

Original paper: Woo S., Park J., Lee J.-Y., Kweon I. S. CBAM: Convolutional Block Attention Module.
ECCV, 2018.

Core idea:
  Channel attention (average-pooled and max-pooled descriptors passed through a shared MLP, summed, then Sigmoid)
  and spatial attention (channel-wise mean/max maps concatenated, then a k×k convolution + Sigmoid) are applied in
  sequence, recalibrating the features along both the channel and spatial dimensions and suppressing redundant responses.

How it is integrated in this project (module enhancement methods, Section 4.4.1 of the paper):
  - All 5 encoder stages use UNetBlock_cbam: "two 3×3 convolutions + BN + ReLU" followed by a CBAMBlock;
  - The decoder keeps the standard U-Net convolution blocks;
  - No auxiliary loss is introduced; training uses only the segmentation loss (enh_cbam.USE_COR = False);
  - reduction = 16 and spatial_kernel = 7 in the 4.4.1 experiments.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    """
    CBAM channel attention.

    Computation: M_c = Sigmoid(MLP(AvgPool(x)) + MLP(MaxPool(x))); the MLP is shared by both paths and
    implemented by two bias-free 1×1 convolutions (C -> C/r -> C).

    Args:
        channels: number of channels C.
        reduction: MLP reduction ratio r.
    """

    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Args:
            x: [B, C, H, W].

        Returns:
            Channel attention weights [B, C, 1, 1], in (0, 1).
        """
        avg_out = self.fc(self.avg_pool(x))  # [B, C, H, W] -> [B, C, 1, 1]
        max_out = self.fc(self.max_pool(x))  # [B, C, H, W] -> [B, C, 1, 1]
        out = avg_out + max_out
        return self.sigmoid(out)  # Channel attention weights [B, C, 1, 1]


class SpatialAttention(nn.Module):
    """
    CBAM spatial attention.

    Computation: M_s = Sigmoid(Conv_k([Mean_c(x); Max_c(x)])), where Mean_c / Max_c are the mean and maximum along the channel dimension.

    Args:
        kernel_size: kernel side length k (padding = k // 2 keeps the size).
    """

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Args:
            x: [B, C, H, W].

        Returns:
            Spatial attention weights [B, 1, H, W], in (0, 1).
        """
        avg_out = torch.mean(x, dim=1, keepdim=True)  # Mean along channels [B, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # Max along channels [B, 1, H, W]
        x_cat = torch.cat([avg_out, max_out], dim=1)  # [B, 2, H, W]
        out = self.conv(x_cat)  # [B, 2, H, W] -> [B, 1, H, W]
        return self.sigmoid(out)  # Spatial attention weights [B, 1, H, W]

class CBAMBlock(nn.Module):
    """
    CBAM module: channel attention first, then spatial attention (in series).

    Computation: x' = x ⊙ M_c(x), y = x' ⊙ M_s(x').

    Args:
        channels: number of channels.
        reduction: reduction ratio of the channel attention MLP.
        spatial_kernel: kernel size of the spatial attention convolution.
    """

    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super(CBAMBlock, self).__init__()
        self.channel_att = ChannelAttention(channels, reduction)
        self.spatial_att = SpatialAttention(spatial_kernel)

    def forward(self, x):
        """[B, C, H, W] -> [B, C, H, W]."""
        x = x * self.channel_att(x)  # Channel weighting: [B, C, H, W] ⊙ [B, C, 1, 1]
        x = x * self.spatial_att(x)  # Spatial weighting: [B, C, H, W] ⊙ [B, 1, H, W]
        return x

class UNetBlock_cbam(nn.Module):
    """
    Encoder convolution block: two 3×3 convolutions (Conv-BN-ReLU) followed by a CBAMBlock.

    Args:
        in_channels / out_channels: number of input / output channels.
        reduction / spatial_kernel: CBAM hyperparameters.
    """

    def __init__(self, in_channels, out_channels, reduction=16, spatial_kernel=7):
        super(UNetBlock_cbam, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.cbam = CBAMBlock(out_channels, reduction, spatial_kernel)  # CBAM module

    def forward(self, x):
        """[B, C_in, H, W] -> [B, C_out, H, W]."""
        x = self.conv_block(x)  # [B, C_in, H, W] -> [B, C_out, H, W]
        x = self.cbam(x)        # Channel + spatial recalibration, shape unchanged
        return x


class UNetBlock(nn.Module):
    """
    Standard U-Net convolution block (used in the decoder, without attention modules).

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
    U-Net with CBAM embedded in all 5 encoder stages.

    Args:
        in_channels: number of input image channels.
        out_channels: number of output classes (1 for binary segmentation).
        init_features: channels f of the first stage.
        reduction: channel attention reduction ratio (clipped to ≥1).
        spatial_kernel: kernel size of the spatial attention convolution.
        **_ignored: hyperparameters of other enhancement methods, ignored.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        init_features: int = 32,
        reduction: int = 16,
        spatial_kernel: int = 7,
        **_ignored,
    ):
        super(UNetModel, self).__init__()
        reduction = max(1, int(reduction))
        spatial_kernel = int(spatial_kernel)
        self.enh_hparams = {
            "reduction": reduction,
            "spatial_kernel": spatial_kernel,
        }  # Record the hyperparameters actually used, for saving in the log

        features = init_features

        # --- Encoder (Downsampling): CBAM after the convolutions of each stage ---
        kw = dict(reduction=reduction, spatial_kernel=spatial_kernel)
        self.encode_layer1 = UNetBlock_cbam(in_channels, features, **kw)
        self.encode_layer2 = UNetBlock_cbam(features, features * 2, **kw)
        self.encode_layer3 = UNetBlock_cbam(features * 2, features * 4, **kw)
        self.encode_layer4 = UNetBlock_cbam(features * 4, features * 8, **kw)
        self.encode_decode_layer = UNetBlock_cbam(features * 8, features * 16, **kw)  # Bottleneck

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
