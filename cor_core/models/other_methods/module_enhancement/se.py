"""
SE (Squeeze-and-Excitation) enhanced U-Net
==========================================

Original paper: Hu J., Shen L., Sun G. Squeeze-and-Excitation Networks. CVPR, 2018.

Core idea:
  Global average pooling of the feature map gives a channel descriptor (Squeeze); a two-layer bottleneck MLP +
  Sigmoid produces channel weights (Excitation), which recalibrate the features channel-wise, suppressing
  redundant/ineffective channels and emphasizing effective ones.

How it is integrated in this project (module enhancement methods, Section 4.4.1 of the paper):
  - All 5 encoder stages (encode_layer1..4 and the bottleneck encode_decode_layer) use UNetBlock_se,
    i.e. "two 3×3 convolutions + BN + ReLU" followed by an SEBlock;
  - The decoder keeps the standard U-Net convolution blocks (UNetBlock, no SE);
  - No auxiliary loss is introduced; training uses only the segmentation loss (enh_se.USE_COR = False);
  - reduction = 16 in the 4.4.1 experiments (experiments/sec4_4_1_module_enhancement.py).
  The model is wrapped by adapters.build_enhancement_model, and the output layer is replaced by patch_out_activation.
"""
import torch
import torch.nn as nn

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation channel attention module.

    Computation: s = Sigmoid(W2 · ReLU(W1 · GAP(x))), output y = x ⊙ s (channel-wise broadcast multiplication).
    W1 and W2 are implemented as 1×1 convolutions, equivalent to fully connected layers.

    Args:
        channels: number of input/output channels C.
        reduction: bottleneck reduction ratio r; the hidden layer has C // r channels.
    """
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),              # Squeeze: [B, C, H, W] -> [B, C, 1, 1]
            nn.Conv2d(channels, channels // reduction, kernel_size=1),  # [B, C, 1, 1] -> [B, C/r, 1, 1]
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1),  # [B, C/r, 1, 1] -> [B, C, 1, 1]
            nn.Sigmoid()                          # Channel weights ∈ (0, 1)
        )

    def forward(self, x):
        """
        Args:
            x: input features [B, C, H, W].

        Returns:
            Channel-recalibrated features [B, C, H, W].
        """
        scale = self.fc(x)                        # Channel weights [B, C, 1, 1]
        return x * scale                          # Channel-wise broadcast multiplication -> [B, C, H, W]

class UNetBlock_se(nn.Module):
    """
    Encoder convolution block: two 3×3 convolutions (Conv-BN-ReLU) followed by an SEBlock.

    Args:
        in_channels: number of input channels.
        out_channels: number of output channels.
        reduction: SE reduction ratio.
    """
    def __init__(self, in_channels, out_channels, reduction=16):
        super(UNetBlock_se, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.se = SEBlock(out_channels, reduction)  # SE channel recalibration after the convolutions

    def forward(self, x):
        """[B, C_in, H, W] -> [B, C_out, H, W] (spatial size unchanged)."""
        x = self.conv_block(x)  # [B, C_in, H, W] -> [B, C_out, H, W]
        x = self.se(x)          # Channel recalibration, shape unchanged
        return x

class UNetBlock(nn.Module):
    """
    Standard U-Net convolution block (used in the decoder, without SE).

    Args:
        in_channels: number of input channels.
        out_channels: number of output channels.
        reduction: unused; only keeps the same signature as UNetBlock_se.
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
    U-Net with SE embedded in all 5 encoder stages.

    Args:
        in_channels: number of input image channels.
        out_channels: number of output classes (1 for binary segmentation).
        init_features: channels f of the first stage; the encoder stages have f, 2f, 4f, 8f, 16f channels.
        reduction: SE reduction ratio (clipped to ≥1).
        **_ignored: hyperparameters of other enhancement methods, ignored.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        init_features: int = 32,
        reduction: int = 16,
        **_ignored,
    ):
        super(UNetModel, self).__init__()
        reduction = max(1, int(reduction))
        self.enh_hparams = {"reduction": reduction}  # Record the hyperparameters actually used, for saving in the log

        features = init_features

        # --- Encoder (Downsampling): SE after the convolutions of each stage ---
        self.encode_layer1 = UNetBlock_se(in_channels, features, reduction=reduction)
        self.encode_layer2 = UNetBlock_se(features, features * 2, reduction=reduction)
        self.encode_layer3 = UNetBlock_se(features * 2, features * 4, reduction=reduction)
        self.encode_layer4 = UNetBlock_se(features * 4, features * 8, reduction=reduction)
        self.encode_decode_layer = UNetBlock_se(
            features * 8, features * 16, reduction=reduction
        )  # Bottleneck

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
            inference: unused (this model has no auxiliary branch; training and inference outputs are identical).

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
