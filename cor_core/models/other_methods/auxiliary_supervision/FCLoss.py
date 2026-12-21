# -*- coding: utf-8 -*-
"""
FC-Loss (Feature Correlation Loss) U-Net
========================================

Original paper: Zhang et al. Deep Learning for Crack Segmentation:
      Redundant-to-Effective Feature Transformation. Automation in Construction, 2025.

Core idea:
  The mean absolute Pearson correlation between channels measures the feature redundancy of each stage and is
  used as a deep-supervision loss to suppress redundancy; in addition, Dropout is applied at the bottleneck and
  works together with FC-Loss to transform redundant features into effective features.

Key points (consistent with the original paper):
  1. Compute the mean inter-channel |Pearson| correlation (FC-Loss) on the five encoder feature maps;
  2. A 1×1 convolution FCL automatically learns the supervision weight of each stage, and the terms are summed with these weights;
  3. Dropout2d at the bottleneck works together with FC-Loss for the "redundant → effective" feature transformation;
  4. At inference the auxiliary branch is pruned and only the segmentation output is kept.

How it is integrated in this project (auxiliary supervision methods, Section 4.4.2 of the paper):
  - The backbone is a standard U-Net; the supervision points are enc1..enc4 and the bottleneck (the same
    5 supervision point locations as the Proposed method), but FC-Loss computes the channel correlation per sample
    at the original resolution, without 16×16 pooling, and has no spatial redundancy term;
  - Training returns (seg, scores), where scores is the weighted FC-Loss scalar, passed by AuxDecorrelationAdapter
    to train_cor; the total loss is L = (1 − w)·L_seg + w·L_FC; in the 4.4.2 experiments w = 0.1, r = 4, p = 0.1.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ChannelCorrelation(nn.Module):
    """
    Mean absolute Pearson correlation between the channels of a feature map (feature redundancy; original resolution, no spatial pooling).

    For the n-th sample, each channel is flattened into a vector v_i of length HW, centered over space and L2-normalized; then:
      r_ij = <v̂_i, v̂_j> (i.e. the Pearson correlation coefficient)
      FC = Σ_n Σ_{i≠j} |r_ij| / (N · C(C−1))
    Returns 0 when the number of channels C < 2.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: feature map [N, C, H, W].

        Returns:
            Scalar, the batch-averaged mean inter-channel |r|.
        """
        if x.ndim != 4:
            raise ValueError(f"expect NCHW, got {tuple(x.shape)}")
        n, c = x.shape[:2]
        if c < 2:
            return x.new_zeros(())

        flat = x.reshape(n, c, -1)                                  # [N, C, H*W]
        centered = flat - flat.mean(dim=2, keepdim=True)            # Subtract the spatial mean
        norm = centered.norm(dim=2, keepdim=True).clamp_min(1e-8)   # [N, C, 1]
        normalized = centered / norm                                # Unit vectors [N, C, H*W]

        corr = torch.bmm(normalized, normalized.transpose(1, 2))    # Pearson correlation matrix [N, C, C]
        eye = torch.eye(c, device=x.device, dtype=x.dtype).unsqueeze(0)  # [1, C, C]
        corr = corr * (1.0 - eye)                                   # Diagonal set to zero
        num_pairs = c * (c - 1)                                     # Number of ordered channel pairs
        return corr.abs().sum() / (num_pairs * n)


class UNetBlock(nn.Module):
    """
    Standard U-Net convolution block: Conv3×3-BN-ReLU-Conv3×3-BN-ReLU.

    Args:
        in_channels / out_channels: number of input / output channels.
    """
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
        """[B, C_in, H, W] -> [B, C_out, H, W]."""
        return self.block(x)


class UNetModel_FCLoss(nn.Module):
    """
    U-Net + FC-Loss deep supervision + bottleneck Dropout.

    Auxiliary loss: denote the FC values of the five stages by FC_k (k = 1..5); the weight network FCL outputs
      λ = Sigmoid(W2·ReLU(W1·FC)), and L_FC = Σ_k λ_k · FC_k, where W1: 5 -> hidden, W2: hidden -> 5 (both 1×1 convolutions).
    λ depends on the FC values themselves, so gradients flow back to both the encoder and FCL.

    Args:
        in_channels: number of input image channels.
        out_channels: number of output classes (1 for binary segmentation).
        init_features: channels f of the first stage.
        factor: FCL reduction factor r (hidden = max(1, 5 // r)); the original paper tries {2,4}, and 4 is used for λ in this comparison.
        dropout_prob: bottleneck Dropout2d probability p; the original paper uses the range 0.1-0.9.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        init_features,
        factor: int = 4,
        dropout_prob: float = 0.1,
    ):
        super().__init__()
        f = init_features
        factor = max(1, int(factor))
        hidden = max(1, 5 // factor)  # Hidden width of FCL; hidden = 1 when r = 4

        self.encode_layer1 = UNetBlock(in_channels, f)
        self.encode_layer2 = UNetBlock(f, f * 2)
        self.encode_layer3 = UNetBlock(f * 2, f * 4)
        self.encode_layer4 = UNetBlock(f * 4, f * 8)
        self.encode_decode_layer = UNetBlock(f * 8, f * 16)  # Bottleneck
        self.pool = nn.MaxPool2d(2, 2)

        self.upconv4 = nn.ConvTranspose2d(f * 16, f * 8, 2, 2)
        self.decode_layer4 = UNetBlock(f * 16, f * 8)
        self.upconv3 = nn.ConvTranspose2d(f * 8, f * 4, 2, 2)
        self.decode_layer3 = UNetBlock(f * 8, f * 4)
        self.upconv2 = nn.ConvTranspose2d(f * 4, f * 2, 2, 2)
        self.decode_layer2 = UNetBlock(f * 4, f * 2)
        self.upconv1 = nn.ConvTranspose2d(f * 2, f, 2, 2)
        self.decode_layer1 = UNetBlock(f * 2, f)

        self.out_layer = nn.Sequential(
            nn.Conv2d(f, out_channels, 1),
            nn.Softmax(dim=1) if out_channels > 1 else nn.Sigmoid(),
        )

        self.correlation = ChannelCorrelation()
        # FCL: takes the five FC values as a 5-channel input and learns the supervision weight λ ∈ (0, 1) of each stage
        self.weight_layer = nn.Sequential(
            nn.Conv2d(5, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 5, kernel_size=1),
            nn.Sigmoid(),
        )
        self.dropout2d = nn.Dropout2d(p=dropout_prob)

    def forward(self, x, inference=False):
        """
        Args:
            x: input image [N, in_channels, H, W]; H and W must be divisible by 16.
            inference: if True, skip FC-Loss and Dropout and return only the segmentation map.

        Returns:
            inference=True: segmentation probability map [N, out_channels, H, W];
            inference=False: (segmentation probability map, weighted FC-Loss scalar).
        """
        enc1 = self.encode_layer1(x)                         # [N, f, H, W]
        enc2 = self.encode_layer2(self.pool(enc1))           # [N, 2f, H/2, W/2]
        enc3 = self.encode_layer3(self.pool(enc2))           # [N, 4f, H/4, W/4]
        enc4 = self.encode_layer4(self.pool(enc3))           # [N, 8f, H/8, W/8]
        bottleneck = self.encode_decode_layer(self.pool(enc4))  # [N, 16f, H/16, W/16]

        scores = None
        if not inference:
            # First compute the five-stage FC-Loss on the clean features, then apply Dropout to the bottleneck
            c1 = self.correlation(enc1)
            c2 = self.correlation(enc2)
            c3 = self.correlation(enc3)
            c4 = self.correlation(enc4)
            c5 = self.correlation(bottleneck)
            stack = torch.stack([c1, c2, c3, c4, c5], dim=0).view(1, 5, 1, 1)  # 5 scalars -> [1, 5, 1, 1]
            weights = self.weight_layer(stack)               # Stage weights λ [1, 5, 1, 1]
            scores = (weights * stack).sum()                 # Σ λ_k·FC_k, scalar

        if self.training and not inference:
            bottleneck = self.dropout2d(bottleneck)          # Only active in training mode; shape unchanged

        dec4 = self.decode_layer4(torch.cat((self.upconv4(bottleneck), enc4), 1))  # [N, 8f, H/8, W/8]
        dec3 = self.decode_layer3(torch.cat((self.upconv3(dec4), enc3), 1))        # [N, 4f, H/4, W/4]
        dec2 = self.decode_layer2(torch.cat((self.upconv2(dec3), enc2), 1))        # [N, 2f, H/2, W/2]
        dec1 = self.decode_layer1(torch.cat((self.upconv1(dec2), enc1), 1))        # [N, f, H, W]
        out = self.out_layer(dec1)                           # [N, out_channels, H, W]

        if inference:
            return out
        return out, scores
