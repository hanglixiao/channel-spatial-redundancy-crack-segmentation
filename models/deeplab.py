"""
DeepLabv3+ semantic segmentation network (ResNet-50 backbone).

Reference:
    Chen L.-C., Zhu Y., Papandreou G., Schroff F., Adam H., 2018.
    Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation.

Key points of the structure:
    The encoder is the torchvision ResNet-50 (dilation rates unchanged; the deepest stage layer4 is at 1/32 resolution),
    followed by ASPP (1x1 + 3x3 with dilation rates 6/12/18 + global average pooling, 5 branches in total) to extract
    multi-scale context. The decoder upsamples the ASPP output to the layer1 resolution (1/4) and concatenates it with
    the shallow features compressed to 48 channels by a 1x1 convolution, applies two 3x3 convolutions, and finally
    upsamples to the original size and outputs the classes with a 1x1 convolution.
    Compared with the original paper: no depthwise separable convolutions are used, the ASPP branches have no
    separate BN, and the classification 1x1 convolution is placed after upsampling.

Role in this project:
    One of the Baseline networks used in Section 4.3.2 of the paper, "Applicability to different
    network architectures" (registry key "deeplabv3plus", randomly initialized by default). The CS redundancy
    constraint version, forward_deeplabv3 in cor_core/models/backbone_cor_forward.py, takes the outputs of the
    five stages layer0 ~ layer4 to compute channel/spatial redundancy, and applies Dropout2d after layer4 and
    before ASPP; this file only provides the original network structure.

Input / output:
    Input  x:   [B, 3, H, W] (the ResNet-50 backbone has a fixed 3-channel input); H and W should preferably be divisible by 32
    Output out: [B, out_features, H, W], un-activated logits
"""
import torch
import torch.nn as nn
import torchvision.models as models

# ========== Atrous convolution module (ASPP) ==========
class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling.

    5 parallel branches: 1x1 convolution, 3x3 convolutions with dilation rates 6/12/18 (padding equal to the dilation
    rate, size unchanged), global average pooling + 1x1 convolution (interpolated back to the original size);
    after concatenation they are fused by 1x1 convolution + BN + ReLU.

    Args:
        in_channels:  number of input channels
        out_channels: number of channels of each branch and of the final output

    Shape: [B, in_channels, h, w] -> [B, out_channels, h, w]
    """
    def __init__(self, in_channels, out_channels):
        super(ASPP, self).__init__()
        self.atrous_block1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, dilation=1, padding=0)
        self.atrous_block6 = nn.Conv2d(in_channels, out_channels, kernel_size=3, dilation=6, padding=6)
        self.atrous_block12 = nn.Conv2d(in_channels, out_channels, kernel_size=3, dilation=12, padding=12)
        self.atrous_block18 = nn.Conv2d(in_channels, out_channels, kernel_size=3, dilation=18, padding=18)
        # Image-level feature branch: global average pooling to 1x1 followed by a 1x1 convolution
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, 1, stride=1)
        )

        # Fuses the 5 branches (5 * out_channels -> out_channels)
        self.conv1 = nn.Conv2d(out_channels * 5, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        """[B, C_in, h, w] -> [B, C_out, h, w]"""
        size = x.shape[2:]

        feat1 = self.atrous_block1(x)       # [B, C_out, h, w]
        feat2 = self.atrous_block6(x)       # [B, C_out, h, w]
        feat3 = self.atrous_block12(x)      # [B, C_out, h, w]
        feat4 = self.atrous_block18(x)      # [B, C_out, h, w]
        feat5 = self.global_avg_pool(x)     # [B, C_out, 1, 1]
        feat5 = nn.functional.interpolate(feat5, size=size, mode='bilinear', align_corners=True)  # -> [B, C_out, h, w]

        x = torch.cat([feat1, feat2, feat3, feat4, feat5], dim=1)  # -> [B, 5*C_out, h, w]
        x = self.conv1(x)                   # -> [B, C_out, h, w]
        x = self.bn(x)
        return self.relu(x)


# ========== DeepLabv3+ main body ==========
class DeepLabV3Plus(nn.Module):
    """
    DeepLabv3+ main network.

    Args:
        n_classes:  number of output classes K
        pretrained: whether to load ImageNet-pretrained ResNet-50 weights
    """
    def __init__(self, n_classes, pretrained=False):
        super(DeepLabV3Plus, self).__init__()
        # Compatible with both the new and old torchvision weight interfaces
        try:
            from torchvision.models import ResNet50_Weights
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            resnet = models.resnet50(weights=weights)
        except (ImportError, AttributeError):
            resnet = models.resnet50(pretrained=pretrained)
        # stem: conv7x7(stride 2) + BN + ReLU + maxpool(stride 2)
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4  # the deepest stage, used for ASPP

        # ASPP extracts multi-scale information
        self.aspp = ASPP(2048, 256)

        # Decoder: fuses shallow and deep features
        # The shallow features (layer1 output, 256 channels) are compressed to 48 channels so that they do not dominate the concatenation
        self.low_level_conv = nn.Sequential(
            nn.Conv2d(256, 48, kernel_size=1),
            nn.BatchNorm2d(48),
            nn.ReLU()
        )
        # Input 304 = 256 from ASPP + 48 from the shallow features
        self.decoder = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )

        self.final = nn.Conv2d(256, n_classes, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: input image [B, 3, H, W]
        Returns:
            segmentation logits [B, n_classes, H, W]
        """
        size = x.shape[2:]

        # Encoder feature extraction (default torchvision ResNet-50, not replaced by atrous convolutions)
        x0 = self.layer0(x)     # [B, 3, H, W] -> [B, 64, H/4, W/4]
        x1 = self.layer1(x0)    # -> [B, 256, H/4, W/4]
        x2 = self.layer2(x1)    # -> [B, 512, H/8, W/8]
        x3 = self.layer3(x2)    # -> [B, 1024, H/16, W/16]
        x4 = self.layer4(x3)  # [B, 2048, H/32, W/32] (the original comment said H/16, but layer4 keeps stride=2 here, so it is actually 1/32)

        # ASPP
        x_aspp = self.aspp(x4)  # -> [B, 256, H/32, W/32]
        x_aspp = nn.functional.interpolate(x_aspp, size=x1.shape[2:], mode='bilinear', align_corners=True)  # -> [B, 256, H/4, W/4]

        # Low-level features
        x_low = self.low_level_conv(x1)     # [B, 256, H/4, W/4] -> [B, 48, H/4, W/4]

        # Concatenation + decoder
        x_cat = torch.cat([x_aspp, x_low], dim=1)   # -> [B, 304, H/4, W/4]
        x = self.decoder(x_cat)                     # -> [B, 256, H/4, W/4]

        # Upsample back to the original size
        x = nn.functional.interpolate(x, size=size, mode='bilinear', align_corners=True)  # -> [B, 256, H, W]
        out = self.final(x)                         # -> [B, K, H, W]

        return out


class Model(nn.Module):
    """Unified entry point for the training framework; keeps DeepLabV3+ and the auxiliary supervision branch, and only returns the segmentation logits.

    Args:
        in_features:   number of input channels; must be 3, otherwise ValueError is raised
        out_features:  number of output classes
        init_features: unused (kept for compatibility with the unified configuration interface)
        pretrained:    whether to load an ImageNet-pretrained backbone
        **kwargs:      other configuration items (ignored)

    Notes: the inner network is stored in self.net; the redundancy-constraint forward pass (forward_deeplabv3)
    accesses submodules such as layer0 ~ layer4, aspp and decoder through net.net.
    """

    def __init__(self, in_features=3, out_features=2, init_features=None, pretrained=False, **kwargs):
        super().__init__()
        if in_features != 3:
            raise ValueError("The DeepLabV3+ ResNet50 backbone has a fixed 3-channel input")
        self.net = DeepLabV3Plus(n_classes=out_features, pretrained=pretrained)

    def forward(self, x):
        """[B, 3, H, W] -> [B, out_features, H, W] logits"""
        out = self.net(x)
        if isinstance(out, tuple):
            return out[0]
        return out
