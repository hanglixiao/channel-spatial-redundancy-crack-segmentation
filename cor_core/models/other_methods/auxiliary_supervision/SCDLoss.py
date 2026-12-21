"""
SCD (Stochastic Channel Decorrelation) auxiliary supervision U-Net
==================================================================

Original paper: Guo J. et al. Stochastic Channel Decorrelation Network and Its Application to
Visual Tracking. 2018.

Core idea:
  In each forward pass a random subset of channels is drawn and the off-diagonal elements of the covariance
  between these channels are penalized, achieving channel decorrelation and reducing feature redundancy at a
  low computational cost.

How it is integrated in this project (auxiliary supervision methods, Section 4.4.2 of the paper):
  - The backbone is a standard U-Net (no module inserted);
  - SCD is computed only on the bottleneck features: a fraction sample_ratio of the channels is randomly sampled
    (0.5 in the 4.4.2 experiments), the channel covariance is computed per sample over spatial positions, the sum of
    squared off-diagonal elements is divided by the number of sampled channels, and the result is averaged over the batch;
  - During training, forward returns (seg, L_SCD), which AuxDecorrelationAdapter passes to train_cor;
    the total loss is L = (1 − w)·L_seg + w·L_SCD; w = 2/3 in the 4.4.2 experiments,
    which is equivalent to the ratio L_task + 2·L_SCD of the original paper (scaled overall by 1/3).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================
# Stochastic Channel Decorrelation (SCD) Loss
# Purpose: compute a feature decorrelation loss on a randomly selected subset of channels
# Input: output feature map of the U-Net bottleneck [B, C, H, W]
# =========================================
class SCDLoss(nn.Module):
    """
    Stochastic channel decorrelation loss.

    In each forward pass K = max(1, int(C·sample_ratio)) channels are randomly selected (torch.randperm, different every time).
    For the b-th sample, let f_k ∈ R^{HW} be the flattened feature of the k-th sampled channel:
      Cov^b_ij = (1/HW)·Σ_p (f_i,p − mean(f_i))(f_j,p − mean(f_j))
      L = (1/B)·Σ_b Σ_{i≠j} (Cov^b_ij)² / K
    """
    def __init__(self, sample_ratio=0.5):
        """
        Args:
            sample_ratio: fraction of channels randomly sampled.
        """
        super(SCDLoss, self).__init__()
        self.sample_ratio = sample_ratio

    def forward(self, x):
        """
        Args:
            x: feature map [B, C, H, W].

        Returns:
            Scalar loss.
        """
        B, C, H, W = x.size()
        # Randomly select a subset of channels
        num_sample = max(1, int(C * self.sample_ratio))
        idx = torch.randperm(C)[:num_sample]
        x_sample = x[:, idx, :, :]  # [B, K, H, W]

        # Flatten the feature map to [B, K, H*W]
        x_flat = x_sample.view(B, x_sample.size(1), -1)  # [B, K, N], N = H*W
        # Compute the channel covariance of each sample (over spatial positions)
        loss = 0
        for b in range(B):
            feat = x_flat[b]  # [K, N]
            feat_mean = feat.mean(dim=1, keepdim=True)  # [K, 1]
            feat_centered = feat - feat_mean
            cov = feat_centered @ feat_centered.t() / feat.size(1)  # [K, K]
            diag = torch.diagonal(cov)
            cov_off_diag = cov - torch.diag(diag)  # Diagonal set to zero
            loss += (cov_off_diag ** 2).sum() / num_sample
        loss = loss / B  # Average over samples

        return loss


class UNetBlock(nn.Module):
    """
    Standard U-Net convolution block: Conv3×3-BN-ReLU-Conv3×3-BN-ReLU.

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

class UNetModel_SCD(nn.Module):
    """
    Standard U-Net + SCD auxiliary loss on the bottleneck.

    Args:
        in_channels: number of input image channels.
        out_channels: number of output classes (1 for binary segmentation).
        init_features: channels f of the first stage; the bottleneck has 16f channels.
        sample_ratio: SCD channel sampling ratio.
    """
    def __init__(self, in_channels, out_channels, init_features, sample_ratio=0.5):
        super(UNetModel_SCD, self).__init__()

        features = init_features

        # --- Encoder (Downsampling) ---
        self.encode_layer1 = UNetBlock(in_channels, features)
        self.encode_layer2 = UNetBlock(features, features * 2)
        self.encode_layer3 = UNetBlock(features * 2, features * 4)
        self.encode_layer4 = UNetBlock(features * 4, features * 8)
        self.encode_decode_layer = UNetBlock(features * 8, features * 16)  # Bottleneck

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        #self.drop = nn.Dropout(p=0.1)
        # --- Decoder (Upsampling and Concatenation) ---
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

        # SCD loss calculator (the attribute name is kept from the old code; it actually computes SCD, not the average response)
        self.avg_response_calculator = SCDLoss(sample_ratio=sample_ratio)

    def forward(self, x, inference=False):
        """
        Args:
            x: input image [N, in_channels, H, W]; H and W must be divisible by 16.
            inference: if True, return only the segmentation map and do not compute SCD.

        Returns:
            inference=True: segmentation probability map [N, out_channels, H, W];
            inference=False: (segmentation probability map, SCD scalar loss).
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
        #bottleneck = self.drop(bottleneck)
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

        if not inference:  # Training/validation mode: additionally compute the auxiliary loss

            # SCD on the bottleneck features: (N, features*16, H/16, W/16) -> scalar
            r_s1 = self.avg_response_calculator(bottleneck)

            # Return the main-task (segmentation) output and the auxiliary loss
            return segmentation_output, r_s1

        return segmentation_output  # In inference mode, only the segmentation output is returned
