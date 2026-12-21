# -*- coding: utf-8 -*-
"""
PSPNet (Pyramid Scene Parsing Network) - main structure aligned with Zhao et al. CVPR 2017.

Reference:
    Zhao H., Shi J., Qi X., Wang X., Jia J., 2017.
    Pyramid Scene Parsing Network.

Backbone: ResNet-50/101, output_stride=8 (atrous convolutions)
Head   : PPM → 3×3 bottleneck → 1×1 classifier → bilinear upsample

Key points of the structure:
    Uses the torchvision ResNet and replaces the downsampling of layer3 and layer4 with atrous convolutions
    (dilation 2 and 4, respectively), so that the deepest features stay at 1/8 resolution; the pyramid pooling module
    (PPM, bins = 1/2/3/6) then aggregates global context at different scales, followed by a 3x3 convolution and a
    1x1 classifier to obtain the class scores, which are finally bilinearly interpolated back to the input size.

Role in this project:
    One of the Baseline networks used in Section 4.3.2 of the paper, "Applicability to different
    network architectures" (registry key "pspnet", by default resnet50, random initialization, output_stride=8).
    The CS redundancy constraint version, forward_pspnet in cor_core/models/backbone_cor_forward.py, takes the
    outputs of the five ResNet stages layer0 ~ layer4 to compute channel/spatial redundancy, and applies
    Dropout2d after layer4 and before PPM; this file only provides the original network structure.

Input / output:
    Input  x:   [B, 3, H, W] (the ResNet backbone has a fixed 3-channel RGB input)
    Output out: [B, out_features, H, W], un-activated logits
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


def _load_resnet(name, pretrained=False):
    """
    Build a torchvision ResNet, compatible with both the new and old weight interfaces.

    Args:
        name:       "resnet101" returns ResNet-101; any other name returns ResNet-50
        pretrained: whether to load ImageNet-pretrained weights

    Returns:
        a torchvision.models.ResNet instance

    Newer torchvision uses weights=...; if importing *_Weights fails (older versions),
    it falls back to the pretrained=... argument.
    """
    name = str(name).lower()
    try:
        if name == "resnet101":
            from torchvision.models import ResNet101_Weights
            weights = ResNet101_Weights.DEFAULT if pretrained else None
            return models.resnet101(weights=weights)
        from torchvision.models import ResNet50_Weights
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        return models.resnet50(weights=weights)
    except (ImportError, AttributeError):
        if name == "resnet101":
            return models.resnet101(pretrained=pretrained)
        return models.resnet50(pretrained=pretrained)


def _modify_resnet_output_stride(model, output_stride=8):
    """Turn ResNet layer3/layer4 into atrous convolutions so that output_stride=8.

    Modifies the given ResNet in place: removes the stride=2 downsampling in the first Bottleneck of layer3 and layer4
    (including the 1x1 convolution of the downsample branch), and sets the dilation/padding of the 3x3 convolutions
    there to 2 and 4 respectively, thereby keeping the receptive field without shrinking the feature maps.

    Args:
        model:         torchvision ResNet (Bottleneck structure, e.g. ResNet-50/101)
        output_stride: target output stride; currently only 8 is supported, other values raise ValueError

    Returns:
        None (modified in place)
    """
    if output_stride != 8:
        raise ValueError("Only output_stride=8 is currently implemented")

    def _set_dilation(module, dilation):
        """Set all 3x3 convolutions in module to the given dilation rate (padding synchronized), and change stride=2 convolutions to stride=1."""
        for m in module.modules():
            if isinstance(m, nn.Conv2d):
                if m.kernel_size == (3, 3):
                    m.dilation = (dilation, dilation)
                    m.padding = (dilation, dilation)
                if m.stride == (2, 2):
                    m.stride = (1, 1)

    # layer3: remove downsampling, dilation=2
    if model.layer3[0].conv2.stride == (2, 2):
        model.layer3[0].conv2.stride = (1, 1)
    if model.layer3[0].downsample is not None:
        model.layer3[0].downsample[0].stride = (1, 1)
    _set_dilation(model.layer3, dilation=2)

    # layer4: remove downsampling, dilation=4
    if model.layer4[0].conv2.stride == (2, 2):
        model.layer4[0].conv2.stride = (1, 1)
    if model.layer4[0].downsample is not None:
        model.layer4[0].downsample[0].stride = (1, 1)
    _set_dilation(model.layer4, dilation=4)


class PPM(nn.Module):
    """Pyramid Pooling Module (Section 3.2 of the PSPNet paper).

    Applies adaptive average pooling to the input with the output sizes given by bins (default 1x1, 2x2, 3x3, 6x6);
    each branch reduces the channels to in_dim/4 with a 1x1 convolution and is bilinearly interpolated back to the
    original size; finally all branches are concatenated with the original features.

    Args:
        in_dim: number of input channels C
        bins:   pooled output side length of each pyramid branch

    Shape: [B, C, h, w] -> [B, C + len(bins) * C/4, h, w] ([B, 2C, h, w] with the default bins)
    """

    def __init__(self, in_dim, bins=(1, 2, 3, 6)):
        super().__init__()
        reduction_dim = in_dim // 4
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(bin_size),
                nn.Conv2d(in_dim, reduction_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(reduction_dim),
                nn.ReLU(inplace=True),
            )
            for bin_size in bins
        ])

    def forward(self, x):
        """[B, C, h, w] -> [B, C + len(bins) * C/4, h, w]"""
        h, w = x.shape[2:]
        pyramid = [x]
        for stage in self.stages:
            y = stage(x)                    # [B, C, h, w] -> [B, C/4, bin, bin]
            pyramid.append(F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False))  # -> [B, C/4, h, w]
        return torch.cat(pyramid, dim=1)


class PSPNet(nn.Module):
    """
    PSPNet main network.

    Args:
        n_classes:     number of output classes K
        backbone:      "resnet50" or "resnet101"
        pretrained:    whether to load an ImageNet-pretrained backbone
        output_stride: backbone output stride; currently only 8 is supported

    Note: for any other backbone name, _load_resnet still returns ResNet-50 but backbone_dim is set to 512,
    which does not match the actual 2048 channels; therefore only resnet50 / resnet101 should be passed.
    """
    def __init__(self, n_classes, backbone="resnet50", pretrained=False, output_stride=8):
        super().__init__()
        resnet = _load_resnet(backbone, pretrained=pretrained)
        _modify_resnet_output_stride(resnet, output_stride=output_stride)

        # stem: conv7x7(stride 2) + BN + ReLU + maxpool(stride 2), 4x downsampling in total
        self.layer0 = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
        )
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        backbone_dim = 2048 if str(backbone).lower() in ("resnet50", "resnet101") else 512
        self.ppm = PPM(backbone_dim)
        ppm_out_dim = backbone_dim * 2  # original features + 4 branches of C/4

        # 3x3 convolution fuses the pyramid features and reduces them to 512 channels
        self.bottleneck = nn.Sequential(
            nn.Conv2d(ppm_out_dim, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )
        self.classifier = nn.Conv2d(512, n_classes, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: input image [B, 3, H, W]
        Returns:
            segmentation logits [B, n_classes, H, W]
        """
        # The shapes below are for ResNet-50/101 with output_stride=8
        input_size = x.shape[2:]
        x = self.layer0(x)      # [B, 3, H, W] -> [B, 64, H/4, W/4]
        x = self.layer1(x)      # -> [B, 256, H/4, W/4]
        x = self.layer2(x)      # -> [B, 512, H/8, W/8]
        x = self.layer3(x)      # -> [B, 1024, H/8, W/8] (atrous convolution, no further downsampling)
        x = self.layer4(x)      # -> [B, 2048, H/8, W/8]

        x = self.ppm(x)         # -> [B, 4096, H/8, W/8]
        x = self.bottleneck(x)  # -> [B, 512, H/8, W/8]
        x = self.classifier(x)  # -> [B, K, H/8, W/8]
        x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)  # -> [B, K, H, W]
        return x


class Model(nn.Module):
    """Unified entry point for the training framework.

    Args:
        in_features:   number of input channels; must be 3, otherwise ValueError is raised
        out_features:  number of output classes
        init_features: unused (kept for compatibility with the unified configuration interface)
        backbone:      "resnet50" / "resnet101"
        pretrained:    whether to load an ImageNet-pretrained backbone
        output_stride: backbone output stride (only 8 is supported)
        **kwargs:      other configuration items (ignored)

    Notes: the inner network is stored in self.net; the redundancy-constraint forward pass (forward_pspnet)
    accesses submodules such as layer0 ~ layer4 and ppm through net.net.
    """

    def __init__(
        self,
        in_features=3,
        out_features=2,
        init_features=None,
        backbone="resnet50",
        pretrained=False,
        output_stride=8,
        **kwargs,
    ):
        super().__init__()
        if in_features != 3:
            raise ValueError("The PSPNet ResNet backbone has a fixed 3-channel RGB image input")
        self.net = PSPNet(
            n_classes=out_features,
            backbone=backbone,
            pretrained=pretrained,
            output_stride=output_stride,
        )

    def forward(self, x):
        """[B, 3, H, W] -> [B, out_features, H, W] logits"""
        return self.net(x)
