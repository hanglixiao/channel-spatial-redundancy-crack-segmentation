# -*- coding: utf-8 -*-
"""
U-Net backbone (Section 2.3 of the paper, Table 1) and its encoder redundancy supervision points
====================================================

4 encoder stages + 1 bottleneck; each stage applies two 3×3 convolutions followed by FRM, giving (c_k, s_k), k = 1..5;
the bottleneck applies Dropout2d after the measure.
The decoder and output layer keep the standard U-Net structure; at inference (inference=True) the redundancy is not computed.

The four models Baseline / C / S / CS share this backbone and differ only in the redundancy terms used in the training loss.

Channels and resolution of each stage (init_features = f, input [N, C_in, H, W], H and W must be divisible by 16):
    encode_layer1        [N, f,   H,    W   ]   → c1, s1
    encode_layer2        [N, 2f,  H/2,  W/2 ]   → c2, s2
    encode_layer3        [N, 4f,  H/4,  W/4 ]   → c3, s3
    encode_layer4        [N, 8f,  H/8,  W/8 ]   → c4, s4
    encode_decode_layer  [N, 16f, H/16, W/16]   → c5, s5 (bottleneck)
    The decoder upsamples stage by stage and concatenates with the encoder features of the same scale (skip connection); output [N, out_features, H, W].
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from .FRM import FeatureRedundancyMeasure


class EncodeBlock(nn.Module):
    """
    Encoder block: two (3×3 conv → BN → ReLU), then (c, s) is computed.

    Args:
        in_channels / out_channels: input and output channels; the spatial size is unchanged (padding=1).
        num_patches / channel_pool / spatial_min_dist: passed to FRM, see FRM.py.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        num_patches=16,
        channel_pool=16,
        spatial_min_dist=2,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.frm = FeatureRedundancyMeasure(
            num_patches=num_patches,
            channel_pool=channel_pool,
            spatial_min_dist=spatial_min_dist,
        )

    def forward(self, x, calc_redundancy=True):
        """
        Args:
            x: [N, in_channels, H, W].
            calc_redundancy: if False, FRM is skipped (inference stage) and c, s are returned as None.

        Returns:
            (features [N, out_channels, H, W], c, s); FRM only reads the features and does not change the main-path output.
        """
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        c = s = None
        if calc_redundancy:
            c, s = self.frm(x)
        return x, c, s


class EncodeBlockBottleneck(EncodeBlock):
    """Bottleneck: (c, s) is computed first, then Dropout2d is applied."""

    def __init__(
        self,
        in_channels,
        out_channels,
        num_patches=16,
        dropout_prob=0.1,
        channel_pool=16,
        spatial_min_dist=2,
    ):
        super().__init__(in_channels, out_channels, num_patches, channel_pool, spatial_min_dist)
        self.dropout2d = nn.Dropout2d(p=dropout_prob)

    def forward(self, x, calc_redundancy=True):
        x, c, s = super().forward(x, calc_redundancy)
        # Redundancy is measured before Dropout so that randomly zeroed channels do not disturb the correlation statistics
        x = self.dropout2d(x)
        return x, c, s


class DecodeBlock(nn.Module):
    """Decoder block: two (3×3 conv → BN → ReLU); in_channels is the channel count after concatenating the upsampled features with the skip features."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetCOR(nn.Module):
    """
    U-Net with encoder redundancy supervision points.

    Args:
        in_features / out_features / init_features: input channels, number of output classes (binary = 1), channels of the first stage.
        dropout_prob: Dropout2d probability at the bottleneck.
        num_patches / channel_pool / spatial_min_dist: see FRM.
    """

    def __init__(
        self,
        in_features,
        out_features,
        init_features,
        dropout_prob=0.1,
        num_patches=16,
        channel_pool=16,
        spatial_min_dist=2,
    ):
        super().__init__()
        f = init_features
        frm_kw = dict(
            num_patches=num_patches,
            channel_pool=channel_pool,
            spatial_min_dist=spatial_min_dist,
        )

        self.encode_layer1 = EncodeBlock(in_features, f, **frm_kw)
        self.encode_layer2 = EncodeBlock(f, f * 2, **frm_kw)
        self.encode_layer3 = EncodeBlock(f * 2, f * 4, **frm_kw)
        self.encode_layer4 = EncodeBlock(f * 4, f * 8, **frm_kw)
        self.encode_decode_layer = EncodeBlockBottleneck(
            f * 8, f * 16, dropout_prob=dropout_prob, **frm_kw
        )
        # 2×2 max pooling between encoder stages, halving the resolution
        self.pool = nn.MaxPool2d(2, 2)

        # 2×2 transposed convolution: doubles the resolution and halves the channels
        self.upconv4 = nn.ConvTranspose2d(f * 16, f * 8, 2, 2)
        self.upconv3 = nn.ConvTranspose2d(f * 8, f * 4, 2, 2)
        self.upconv2 = nn.ConvTranspose2d(f * 4, f * 2, 2, 2)
        self.upconv1 = nn.ConvTranspose2d(f * 2, f, 2, 2)

        self.decode_layer4 = DecodeBlock(f * 16, f * 8)
        self.decode_layer3 = DecodeBlock(f * 8, f * 4)
        self.decode_layer2 = DecodeBlock(f * 4, f * 2)
        self.decode_layer1 = DecodeBlock(f * 2, f)

        # 1×1 convolution mapping to the number of classes; the output is probabilities, not logits:
        # Sigmoid for binary (out_features=1), channel-wise Softmax for multi-class
        self.out_layer = nn.Sequential(
            nn.Conv2d(f, out_features, 1),
            nn.Softmax(dim=1) if out_features > 1 else nn.Sigmoid(),
        )

    def _forward_features(
        self, x, inference: bool
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        Returns (segmentation probability map, [c1..c5], [s1..s5]); c/s are None when inference=True.

        Args:
            x: input image [N, in_features, H, W].
            inference: if True, redundancy is not computed, saving inference cost.

        Returns:
            out: [N, out_features, H, W], probability map with values in (0, 1).
            [c1..c5] / [s1..s5]: channel / spatial redundancy of the 5 encoder stages (0-dim tensors).
        """
        calc = not inference
        # Encoder path, shapes as in the module docstring
        enc1, c1, s1 = self.encode_layer1(x, calc_redundancy=calc)                    # [N, f, H, W]
        enc2, c2, s2 = self.encode_layer2(self.pool(enc1), calc_redundancy=calc)      # [N, 2f, H/2, W/2]
        enc3, c3, s3 = self.encode_layer3(self.pool(enc2), calc_redundancy=calc)      # [N, 4f, H/4, W/4]
        enc4, c4, s4 = self.encode_layer4(self.pool(enc3), calc_redundancy=calc)      # [N, 8f, H/8, W/8]
        bottleneck, c5, s5 = self.encode_decode_layer(self.pool(enc4), calc_redundancy=calc)  # [N, 16f, H/16, W/16]

        # Decoder path: upsample → concatenate with same-scale encoder features along the channel dimension → decoder block
        dec4 = self.decode_layer4(torch.cat((self.upconv4(bottleneck), enc4), 1))  # [N, 8f, H/8, W/8]
        dec3 = self.decode_layer3(torch.cat((self.upconv3(dec4), enc3), 1))        # [N, 4f, H/4, W/4]
        dec2 = self.decode_layer2(torch.cat((self.upconv2(dec3), enc2), 1))        # [N, 2f, H/2, W/2]
        dec1 = self.decode_layer1(torch.cat((self.upconv1(dec2), enc1), 1))        # [N, f, H, W]
        out = self.out_layer(dec1)                                                 # [N, out_features, H, W]
        return out, [c1, c2, c3, c4, c5], [s1, s2, s3, s4, s5]
