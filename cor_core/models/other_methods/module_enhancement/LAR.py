"""
LAR (redundant feature reuse) module enhanced U-Net
===================================================

Original paper:
  Hu X., Xu S., Jing L., 2023. Lightweight attention-guided redundancy-reuse network for
  real-time semantic segmentation. IET Image Processing 17 (9): 2649–2658.
  https://doi.org/10.1049/ipr2.12816

The original LARNet consists of multi-scale asymmetric redundancy-reuse modules (MAR) in the encoder and efficient
attention fusion modules (EAF) in the decoder. This project only takes MAR as the encoder block embedded in U-Net and
does not use EAF; MAR is also implemented as a simplified version (no dilated convolution, no SE, two branches).

Core idea:
  Borrowing Ghost's idea of "reusing redundant features via cheap operations": a 1×1 convolution first produces a small
  number of primary features, and a depthwise convolution then generates similar features; the similar features are
  split into two halves, processed respectively by strip depthwise convolutions (3×1→1×3, enlarging the directional
  receptive field) and a 3×3 depthwise convolution (local details); the result is concatenated with the input (reusing
  the original features), channel-shuffled, and projected to the output channels by a 1×1 convolution.

How it is integrated in this project (module enhancement methods, Section 4.4.1 of the paper):
  - encode_layer1 keeps the standard U-Net convolution block;
  - encode_layer2..4 and the bottleneck replace the original "two 3×3 convolutions" with the MAR module;
  - The decoder keeps the standard U-Net convolution blocks;
  - No auxiliary loss is introduced; training uses only the segmentation loss (enh_lar.USE_COR = False);
  - ghost_ratio = 0.5 and groups_shuffle = 2 in the 4.4.1 experiments.
"""
import torch
import torch.nn as nn

def channel_shuffle(x, groups):
    """
    Channel shuffle (ShuffleNet style): split the channels into groups and interleave them, promoting information exchange between groups.

    Args:
        x: [N, C, H, W]; C must be divisible by groups.
        groups: number of groups g.

    Returns:
        Channel-shuffled tensor [N, C, H, W].
    """
    N, C, H, W = x.size()
    assert C % groups == 0, "channels must be divisible by groups"
    per_group = C // groups
    x = x.view(N, groups, per_group, H, W)     # [N, g, C/g, H, W]
    x = x.permute(0, 2, 1, 3, 4).contiguous()  # [N, C/g, g, H, W]
    x = x.view(N, C, H, W)                     # Flatten back to [N, C, H, W]
    return x

class MAR(nn.Module):
    """
    MAR module (no dilation, no SE, two branches), used as the encoder block of the LAR method.

    Let P = max(1, int(in_channels × ghost_ratio)), Pa = P // 2, Pb = P − Pa.
    Data flow:
      x [B, Cin, H, W]
        -> 1×1 primary convolution          -> primary [B, P, H, W]
        -> 3×3 depthwise similar features   -> similar [B, P, H, W]
        -> split into [B, Pa] / [B, Pb], passed through branchA / branchB respectively
        -> concatenate merged [B, P] with the input x [B, Cin] -> [B, P + Cin]
        -> channel shuffle -> 1×1 projection -> [B, out_channels, H, W]

    Args:
        in_channels: number of input channels Cin.
        out_channels: number of output channels.
        ghost_ratio: ratio of primary feature channels to input channels.
        groups_shuffle: number of channel shuffle groups; shuffling is skipped if ≤1 or if the channel count is not divisible.
    """

    def __init__(self, in_channels, out_channels, ghost_ratio=0.5, groups_shuffle=2):
        super().__init__()
        self.primary_channels = max(1, int(in_channels * ghost_ratio))

        # Primary channels 1×1: Cin -> P
        self.primary_pw = nn.Sequential(
            nn.Conv2d(in_channels, self.primary_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.primary_channels),
            nn.ReLU(inplace=True)
        )

        # Depthwise 3×3 generates similar features (P -> P)
        self.dw_similar = nn.Conv2d(self.primary_channels, self.primary_channels,
                                    kernel_size=3, padding=1, groups=self.primary_channels, bias=False)
        self.bn_similar = nn.BatchNorm2d(self.primary_channels)
        self.act_similar = nn.ReLU(inplace=True)

        # Channel split between the branches
        ch_a = self.primary_channels // 2
        ch_b = self.primary_channels - ch_a

        # BranchA: depthwise 3×1 -> depthwise 1×3 -> 1×1 (strip convolutions, enlarging the vertical/horizontal receptive field)
        self.branchA = nn.Sequential(
            nn.Conv2d(ch_a, ch_a, kernel_size=(3, 1), padding=(1, 0), groups=ch_a, bias=False),
            nn.BatchNorm2d(ch_a),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_a, ch_a, kernel_size=(1, 3), padding=(0, 1), groups=ch_a, bias=False),
            nn.BatchNorm2d(ch_a),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_a, ch_a, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch_a),
            nn.ReLU(inplace=True)
        )

        # BranchB: 3×3 depthwise + pointwise (local details)
        self.branchB = nn.Sequential(
            nn.Conv2d(ch_b, ch_b, kernel_size=3, padding=1, groups=ch_b, bias=False),
            nn.BatchNorm2d(ch_b),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_b, ch_b, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch_b),
            nn.ReLU(inplace=True)
        )

        # Channels after concatenation = P (outputs of both branches) + Cin (reused input features); 1×1 projection to out_channels
        concat_c = self.primary_channels + in_channels
        self.project = nn.Sequential(
            nn.Conv2d(concat_c, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.groups_shuffle = groups_shuffle

    def forward(self, x):
        """
        Args:
            x: [B, Cin, H, W].

        Returns:
            [B, out_channels, H, W] (spatial size unchanged).
        """
        primary = self.primary_pw(x)          # [B, Cin, H, W] -> [B, P, H, W]
        similar = self.dw_similar(primary)    # Depthwise 3×3, [B, P, H, W]
        similar = self.bn_similar(similar)
        similar = self.act_similar(similar)

        ch = similar.shape[1]
        ch_a = ch // 2
        ch_b = ch - ch_a
        part_a = similar[:, :ch_a, ...]       # [B, Pa, H, W]
        part_b = similar[:, ch_a:, ...]       # [B, Pb, H, W]

        out_a = self.branchA(part_a)          # [B, Pa, H, W]
        out_b = self.branchB(part_b)          # [B, Pb, H, W]

        merged = torch.cat([out_a, out_b], dim=1)  # [B, P, H, W]
        concat = torch.cat([merged, x], dim=1)     # Reuse the input features -> [B, P + Cin, H, W]

        if self.groups_shuffle > 1 and concat.shape[1] % self.groups_shuffle == 0:
            concat = channel_shuffle(concat, self.groups_shuffle)  # Shape unchanged

        out = self.project(concat)            # [B, P + Cin, H, W] -> [B, out_channels, H, W]
        return out

class UNetBlock(nn.Module):
    """
    Standard U-Net convolution block (used by encode_layer1 and the decoder).

    Args:
        in_channels / out_channels: number of input / output channels.
    """
    def __init__(self, in_channels, out_channels):
        super(UNetBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        """[B, C_in, H, W] -> [B, C_out, H, W]."""
        return self.block(x)

class UNetModel(nn.Module):
    """
    U-Net using the MAR module in encoder stages 2-5 (LAR comparison method).

    Args:
        in_channels: number of input image channels.
        out_channels: number of output classes (1 for binary segmentation).
        init_features: channels f of the first stage.
        ghost_ratio: MAR primary feature channel ratio.
        groups_shuffle: number of channel shuffle groups (clipped to ≥1).
        **_ignored: hyperparameters of other enhancement methods, ignored.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        init_features: int = 32,
        ghost_ratio: float = 0.5,
        groups_shuffle: int = 2,
        **_ignored,
    ):
        super(UNetModel, self).__init__()
        ghost_ratio = float(ghost_ratio)
        groups_shuffle = max(1, int(groups_shuffle))
        self.enh_hparams = {
            "ghost_ratio": ghost_ratio,
            "groups_shuffle": groups_shuffle,
        }  # Record the hyperparameters actually used, for saving in the log

        features = init_features
        mkw = dict(ghost_ratio=ghost_ratio, groups_shuffle=groups_shuffle)

        # --- Encoder (Downsampling): standard convolutions in stage 1, MAR in stages 2-5 ---
        self.encode_layer1 = UNetBlock(in_channels, features)
        self.encode_layer2 = MAR(features, features * 2, **mkw)
        self.encode_layer3 = MAR(features * 2, features * 4, **mkw)
        self.encode_layer4 = MAR(features * 4, features * 8, **mkw)
        self.encode_decode_layer = MAR(features * 8, features * 16, **mkw)  # Bottleneck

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

        # Output layer
        segmentation_output = self.out_layer(dec1)  # (N, out_channels, H, W)

        return segmentation_output
