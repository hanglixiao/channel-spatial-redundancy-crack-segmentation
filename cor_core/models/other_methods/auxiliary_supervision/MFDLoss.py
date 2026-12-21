# -*- coding: utf-8 -*-
"""
Multi-stage feature decorrelation (MFD Loss)
============================================

Original paper: Zhu et al., arXiv:2308.12880.

Core idea:
  Compute the Pearson correlation between channels on the features of each encoder stage, penalize the
  off-diagonal terms (decorrelating different channels), and sum over stages as multi-stage auxiliary supervision.

Single stage (Eqs. 5 and 6 of the original paper):
  A channel observation is the 2D feature map of that sample; the mean is computed along the batch dimension.
  F_ij is the Pearson correlation of the centered feature maps over batch and spatial positions.
  L = Σ_{i≠j} F_ij² / (C(C-1))

With a batch size smaller than 2 the correlation is undefined and 0 is returned (with validation batch=1 this
does not affect IoU-based model selection).

How it is integrated in this project (auxiliary supervision methods, Section 4.4.2 of the paper):
  - The backbone is a standard U-Net; the supervision points are enc1..enc4 and the bottleneck (5 stages in total);
  - The auxiliary loss L_MFD = Σ_{k=1..5} L_k (summed, not averaged) is passed by AuxDecorrelationAdapter to
    train_cor; the total loss is L = (1 − w)·L_seg + w·L_MFD; w = 0.1 in the 4.4.2 experiments.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MFDLoss(nn.Module):
    """
    Single-stage channel Pearson decorrelation. Input [B, C, H, W].

    Computation:
      x̃ = x − mean_B(x) (centered along the batch dimension for each channel and each spatial position)
      flatten x̃ of channel i into a vector u_i of length B·H·W and L2-normalize it
      F_ij = <û_i, û_j>
      L = Σ_{i≠j} F_ij² / (C(C−1))
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: feature map [B, C, H, W].

        Returns:
            Scalar loss; 0 when B < 2 or C < 2.
        """
        if x.dim() != 4:
            raise ValueError(f"expected [B,C,H,W], got {tuple(x.shape)}")
        b, c = x.shape[:2]
        if b < 2 or c < 2:
            return x.new_zeros(())

        centered = x - x.mean(dim=0, keepdim=True)                # Centered along the batch dimension [B, C, H, W]
        feat = centered.permute(1, 0, 2, 3).reshape(c, -1)        # [C, B, H, W] -> [C, B*H*W]
        norm = feat.norm(dim=1, keepdim=True).clamp_min(1e-8)     # [C, 1]
        corr = (feat / norm) @ (feat / norm).t()                  # Correlation matrix [C, C]
        eye = torch.eye(c, device=x.device, dtype=x.dtype)
        off = corr * (1.0 - eye)                                  # Diagonal set to zero
        return (off ** 2).sum() / (c * (c - 1))


class UNetBlock(nn.Module):
    """
    Standard U-Net convolution block: Conv3×3-BN-ReLU-Conv3×3-BN-ReLU.

    Args:
        in_channels / out_channels: number of input / output channels.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        """[B, C_in, H, W] -> [B, C_out, H, W]."""
        return self.block(x)


class UNetModel_MFD(nn.Module):
    """
    U-Net + five-stage MFD.

    The supervision points correspond to "MFD on all of Stage 0-4" in the original paper: enc1, enc2, enc3, enc4, bottleneck.
    The auxiliary loss is the sum of the five stage-wise L_MFD terms, without further averaging.

    Args:
        in_channels: number of input image channels.
        out_channels: number of output classes (1 for binary segmentation).
        init_features: channels f of the first stage.
    """

    def __init__(self, in_channels, out_channels, init_features):
        super().__init__()
        features = init_features

        self.encode_layer1 = UNetBlock(in_channels, features)
        self.encode_layer2 = UNetBlock(features, features * 2)
        self.encode_layer3 = UNetBlock(features * 2, features * 4)
        self.encode_layer4 = UNetBlock(features * 4, features * 8)
        self.encode_decode_layer = UNetBlock(features * 8, features * 16)  # Bottleneck

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decode_layer4 = UNetBlock(features * 16, features * 8)
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decode_layer3 = UNetBlock(features * 8, features * 4)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decode_layer2 = UNetBlock(features * 4, features * 2)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decode_layer1 = UNetBlock(features * 2, features)

        self.out_layer = nn.Sequential(
            nn.Conv2d(features, out_channels, kernel_size=1, padding=0, stride=1),
            nn.Sigmoid() if out_channels <= 1 else nn.Softmax(dim=1),
        )
        self.mfd = MFDLoss()

    def forward(self, x, inference=False):
        """
        Args:
            x: input image [N, in_channels, H, W]; H and W must be divisible by 16.
            inference: if True, return only the segmentation map and do not compute MFD.

        Returns:
            inference=True: segmentation probability map [N, out_channels, H, W];
            inference=False: (segmentation probability map, sum of the five-stage MFD, scalar).
        """
        enc1 = self.encode_layer1(x)                            # [N, f, H, W]
        enc2 = self.encode_layer2(self.pool(enc1))              # [N, 2f, H/2, W/2]
        enc3 = self.encode_layer3(self.pool(enc2))              # [N, 4f, H/4, W/4]
        enc4 = self.encode_layer4(self.pool(enc3))              # [N, 8f, H/8, W/8]
        bottleneck = self.encode_decode_layer(self.pool(enc4))  # [N, 16f, H/16, W/16]

        dec4 = self.decode_layer4(torch.cat((self.upconv4(bottleneck), enc4), dim=1))  # [N, 8f, H/8, W/8]
        dec3 = self.decode_layer3(torch.cat((self.upconv3(dec4), enc3), dim=1))        # [N, 4f, H/4, W/4]
        dec2 = self.decode_layer2(torch.cat((self.upconv2(dec3), enc2), dim=1))        # [N, 2f, H/2, W/2]
        dec1 = self.decode_layer1(torch.cat((self.upconv1(dec2), enc1), dim=1))        # [N, f, H, W]
        segmentation_output = self.out_layer(dec1)              # [N, out_channels, H, W]

        if inference:
            return segmentation_output

        # MFD of the five encoder stages, summed directly; scalar
        scores = (
            self.mfd(enc1)
            + self.mfd(enc2)
            + self.mfd(enc3)
            + self.mfd(enc4)
            + self.mfd(bottleneck)
        )
        return segmentation_output, scores
