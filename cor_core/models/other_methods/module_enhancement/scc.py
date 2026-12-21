"""
SCC (SCConv, Spatial and Channel Reconstruction Convolution) enhanced U-Net
===========================================================================

Original paper: Li J., Wen Y., He L. SCConv: Spatial and Channel Reconstruction Convolution for
Feature Redundancy. CVPR, 2023.

Core idea:
  SCConv consists of a Spatial Reconstruction Unit (SRU) followed by a Channel Reconstruction Unit (CRU).
  - SRU: the GroupNorm scaling factors γ measure the information content of each channel; a gate splits the
    features into an "information-rich" part and a "less informative" part, which are then cross-added and
    reconstructed, suppressing spatial redundancy;
  - CRU: the channels are split into an upper and a lower part by ratio α; the upper part extracts rich features
    with group convolution + pointwise convolution, the lower part uses a cheap pointwise convolution and reuses
    the original features; finally global pooling + Softmax fuse them adaptively, suppressing channel redundancy.

How it is integrated in this project (module enhancement methods, Section 4.4.1 of the paper):
  - All 5 encoder stages use UNetBlock_scc: "two 3×3 convolutions + BN + ReLU" followed by ScConv (SRU→CRU);
  - The decoder keeps the standard U-Net convolution blocks;
  - No auxiliary loss is introduced; training uses only the segmentation loss (enh_scc.USE_COR = False);
  - In the 4.4.1 experiments alpha = 0.5, squeeze_radio = 2, group_size = 2, group_kernel_size = 3,
    group_num = 4, gate_treshold = 0.5.
"""
import torch
import torch.nn.functional as F
import torch.nn as nn

class GroupBatchnorm2d(nn.Module):
    """
    Self-implemented group normalization (standardization within each group of each sample, followed by a per-channel affine transform).

    Only used when SRU has torch_gn=False; this project defaults to torch_gn=True and uses nn.GroupNorm.

    Args:
        c_num: number of channels C.
        group_num: number of groups G (must be ≤ C).
        eps: small constant to avoid division by zero.
    """
    def __init__(self, c_num: int,
                 group_num: int = 16,
                 eps: float = 1e-10
                 ):
        super(GroupBatchnorm2d, self).__init__()
        assert c_num >= group_num
        self.group_num = group_num
        self.weight = nn.Parameter(torch.randn(c_num, 1, 1))
        self.bias = nn.Parameter(torch.zeros(c_num, 1, 1))
        self.eps = eps

    def forward(self, x):
        """[N, C, H, W] -> [N, C, H, W]."""
        N, C, H, W = x.size()
        x = x.view(N, self.group_num, -1)       # [N, G, (C/G)·H·W]
        mean = x.mean(dim=2, keepdim=True)
        std = x.std(dim=2, keepdim=True)
        x = (x - mean) / (std + self.eps)
        x = x.view(N, C, H, W)
        return x * self.weight + self.bias      # Per-channel affine transform

class SRU(nn.Module):
    """
    Spatial Reconstruction Unit.

    Computation:
      gn_x = GN(x), w_γ = γ / Σγ (γ are the per-channel scaling parameters of GN)
      r = Sigmoid(gn_x · w_γ)
      w1 = 1 if r > τ, otherwise r;  w2 = 0 if r > τ, otherwise r
      x1 = w1 ⊙ x (information-rich part), x2 = w2 ⊙ x (less informative part)
      output = cross reconstruction [x1_a + x2_b, x1_b + x2_a] (subscripts a/b denote the first/second half of the channels)

    Args:
        oup_channels: number of channels C (must be even and divisible by group_num).
        group_num: number of GroupNorm groups.
        gate_treshold: gate threshold τ.
        torch_gn: True uses nn.GroupNorm, False uses GroupBatchnorm2d.
    """
    def __init__(self,
                 oup_channels: int,
                 group_num: int = 16,
                 gate_treshold: float = 0.5,
                 torch_gn: bool = True
                 ):
        super().__init__()

        self.gn = nn.GroupNorm(num_channels=oup_channels, num_groups=group_num) if torch_gn else GroupBatchnorm2d(
            c_num=oup_channels, group_num=group_num)
        self.gate_treshold = gate_treshold
        self.sigomid = nn.Sigmoid()

    def forward(self, x):
        """[B, C, H, W] -> [B, C, H, W]."""
        gn_x = self.gn(x)                                  # [B, C, H, W]
        w_gamma = self.gn.weight / sum(self.gn.weight)     # Normalized channel information content [C]
        w_gamma = w_gamma.view(1, -1, 1, 1)                # [1, C, 1, 1]
        reweigts = self.sigomid(gn_x * w_gamma)            # Element-wise importance [B, C, H, W]
        # Gate
        w1 = torch.where(reweigts > self.gate_treshold, torch.ones_like(reweigts), reweigts)  # Set to 1 where above the threshold, otherwise keep the original value
        w2 = torch.where(reweigts > self.gate_treshold, torch.zeros_like(reweigts), reweigts)  # Set to 0 where above the threshold, otherwise keep the original value
        x_1 = w1 * x  # Information-rich part [B, C, H, W]
        x_2 = w2 * x  # Less informative part [B, C, H, W]
        y = self.reconstruct(x_1, x_2)
        return y

    def reconstruct(self, x_1, x_2):
        """
        Cross reconstruction: split each part in half along the channels, cross-add the halves, then concatenate.

        Args:
            x_1, x_2: [B, C, H, W].

        Returns:
            [B, C, H, W].
        """
        x_11, x_12 = torch.split(x_1, x_1.size(1) // 2, dim=1)  # Each [B, C/2, H, W]
        x_21, x_22 = torch.split(x_2, x_2.size(1) // 2, dim=1)
        return torch.cat([x_11 + x_22, x_12 + x_21], dim=1)    # [B, C, H, W]

class CRU(nn.Module):
    '''
    Channel Reconstruction Unit.

    Let Cu = int(α·C), Cl = C − Cu, r = squeeze_radio.
      Split: x -> up [B, Cu] / low [B, Cl], each compressed by a 1×1 convolution to Cu/r and Cl/r;
      Transform: Y1 = GWC(up) + PWC1(up) -> [B, C];
                 Y2 = [PWC2(low); low] -> [B, C] (reusing the compressed low features);
      Fuse: out = [Y1; Y2], channel-weighted by Softmax(GAP(out)), then split into two halves that are added -> [B, C].

    Args:
        op_channel: number of channels C.
        alpha: ratio of channels in the upper part, 0 < alpha < 1.
        squeeze_radio: squeeze ratio r.
        group_size: number of groups of the GWC group convolution (parameter name kept from the original implementation).
        group_kernel_size: GWC kernel size.
    '''

    def __init__(self,
                 op_channel: int,
                 alpha: float = 1 / 2,
                 squeeze_radio: int = 2,
                 group_size: int = 2,
                 group_kernel_size: int = 3,
                 ):
        super().__init__()
        self.up_channel = up_channel = int(alpha * op_channel)
        self.low_channel = low_channel = op_channel - up_channel
        self.squeeze1 = nn.Conv2d(up_channel, up_channel // squeeze_radio, kernel_size=1, bias=False)
        self.squeeze2 = nn.Conv2d(low_channel, low_channel // squeeze_radio, kernel_size=1, bias=False)
        # up: group convolution GWC + pointwise convolution PWC1, both output C channels
        self.GWC = nn.Conv2d(up_channel // squeeze_radio, op_channel, kernel_size=group_kernel_size, stride=1,
                             padding=group_kernel_size // 2, groups=group_size)
        self.PWC1 = nn.Conv2d(up_channel // squeeze_radio, op_channel, kernel_size=1, bias=False)
        # low: a pointwise convolution supplies C − Cl/r channels, concatenated with the original low features to C channels
        self.PWC2 = nn.Conv2d(low_channel // squeeze_radio, op_channel - low_channel // squeeze_radio, kernel_size=1,
                              bias=False)
        self.advavg = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        """[B, C, H, W] -> [B, C, H, W]."""
        # Split
        up, low = torch.split(x, [self.up_channel, self.low_channel], dim=1)  # [B, Cu, H, W] / [B, Cl, H, W]
        up, low = self.squeeze1(up), self.squeeze2(low)  # [B, Cu/r, H, W] / [B, Cl/r, H, W]
        # Transform
        Y1 = self.GWC(up) + self.PWC1(up)                # [B, C, H, W]
        Y2 = torch.cat([self.PWC2(low), low], dim=1)     # [B, C − Cl/r, H, W] + [B, Cl/r, H, W] -> [B, C, H, W]
        # Fuse
        out = torch.cat([Y1, Y2], dim=1)                 # [B, 2C, H, W]
        out = F.softmax(self.advavg(out), dim=1) * out   # Weighted by channel attention [B, 2C, 1, 1], shape unchanged
        out1, out2 = torch.split(out, out.size(1) // 2, dim=1)  # Each [B, C, H, W]
        return out1 + out2                               # [B, C, H, W]

class ScConv(nn.Module):
    """
    SCConv: SRU (spatial reconstruction) followed by CRU (channel reconstruction); input and output have the same shape.

    Args:
        op_channel: number of channels C.
        group_num / gate_treshold: SRU hyperparameters.
        alpha / squeeze_radio / group_size / group_kernel_size: CRU hyperparameters.
    """
    def __init__(self,
                 op_channel: int,
                 group_num: int = 4,
                 gate_treshold: float = 0.5,
                 alpha: float = 1 / 2,
                 squeeze_radio: int = 2,
                 group_size: int = 2,
                 group_kernel_size: int = 3,
                 ):
        super().__init__()
        self.SRU = SRU(op_channel,
                       group_num=group_num,
                       gate_treshold=gate_treshold)
        self.CRU = CRU(op_channel,
                       alpha=alpha,
                       squeeze_radio=squeeze_radio,
                       group_size=group_size,
                       group_kernel_size=group_kernel_size)

    def forward(self, x):
        """[B, C, H, W] -> [B, C, H, W]."""
        x = self.SRU(x)  # Spatial reconstruction
        x = self.CRU(x)  # Channel reconstruction
        return x

class UNetBlock_scc(nn.Module):
    """
    Encoder convolution block: two 3×3 convolutions (Conv-BN-ReLU) followed by SCConv (SRU→CRU).

    Args:
        in_channels / out_channels: number of input / output channels.
        group_num: desired number of GroupNorm groups in SRU; if it does not divide out_channels, it is halved repeatedly until it does.
        gate_treshold / alpha / squeeze_radio / group_size / group_kernel_size: SCConv hyperparameters.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        group_num: int = 4,
        gate_treshold: float = 0.5,
        alpha: float = 1 / 2,
        squeeze_radio: int = 2,
        group_size: int = 2,
        group_kernel_size: int = 3,
    ):
        super(UNetBlock_scc, self).__init__()
        # GroupNorm requires channels % group_num == 0
        g = group_num
        while g > 1 and out_channels % g != 0:
            g //= 2
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.scc = ScConv(
            out_channels,
            group_num=g,
            gate_treshold=gate_treshold,
            alpha=alpha,
            squeeze_radio=squeeze_radio,
            group_size=group_size,
            group_kernel_size=group_kernel_size,
        )

    def forward(self, x):
        """[B, C_in, H, W] -> [B, C_out, H, W]."""
        x = self.conv_block(x)  # [B, C_in, H, W] -> [B, C_out, H, W]
        x = self.scc(x)         # SRU + CRU reconstruction, shape unchanged
        return x

class UNetBlock(nn.Module):
    """
    Standard U-Net convolution block (decoder side, no SCConv).

    Args:
        in_channels / out_channels: number of input / output channels.
    """

    def __init__(self, in_channels, out_channels):
        super(UNetBlock, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        """[B, C_in, H, W] -> [B, C_out, H, W]."""
        x = self.conv_block(x)
        return x

class UNetModel(nn.Module):
    """
    Backbone: U-Net; SCConv is attached after the convolutions of all 5 encoder stages
    (Li et al., CVPR 2023, Spatial and Channel Reconstruction Convolution).

    Args:
        in_channels: number of input image channels.
        out_channels: number of output classes (1 for binary segmentation).
        init_features: channels f of the first stage.
        group_num / gate_treshold: SRU hyperparameters.
        alpha / squeeze_radio / group_size / group_kernel_size: CRU hyperparameters.
        **_ignored: hyperparameters of other enhancement methods, ignored.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        init_features: int = 32,
        group_num: int = 4,
        gate_treshold: float = 0.5,
        alpha: float = 1 / 2,
        squeeze_radio: int = 2,
        group_size: int = 2,
        group_kernel_size: int = 3,
        **_ignored,
    ):
        super(UNetModel, self).__init__()
        # Record the hyperparameters actually used, for saving in the log; also used as constructor arguments of each encoder block
        self.enh_hparams = {
            "group_num": int(group_num),
            "gate_treshold": float(gate_treshold),
            "alpha": float(alpha),
            "squeeze_radio": int(squeeze_radio),
            "group_size": int(group_size),
            "group_kernel_size": int(group_kernel_size),
        }
        skw = dict(self.enh_hparams)

        features = init_features

        # --- Encoder (Downsampling): SCConv after the convolutions of each stage ---
        self.encode_layer1 = UNetBlock_scc(in_channels, features, **skw)
        self.encode_layer2 = UNetBlock_scc(features, features * 2, **skw)
        self.encode_layer3 = UNetBlock_scc(features * 2, features * 4, **skw)
        self.encode_layer4 = UNetBlock_scc(features * 4, features * 8, **skw)
        self.encode_decode_layer = UNetBlock_scc(features * 8, features * 16, **skw)  # Bottleneck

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
