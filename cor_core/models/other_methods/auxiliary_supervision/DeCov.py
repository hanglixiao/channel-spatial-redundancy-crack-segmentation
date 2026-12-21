"""
DeCov auxiliary supervision U-Net
=================================

Original paper: Cogswell M., Ahmed F., Girshick R., Zitnick L., Batra D. Reducing Overfitting in Deep
Networks by Decorrelating Representations. ICLR, 2016.

Core idea:
  Estimate the covariance matrix of the hidden representations over a mini-batch and penalize its off-diagonal
  elements (covariances between different units), so that the units learn decorrelated, non-redundant
  representations. The original form is L = 1/2·(||C||_F² − ||diag(C)||²).

How it is integrated in this project (auxiliary supervision methods, Section 4.4.2 of the paper):
  - The backbone is a standard U-Net (encoder/decoder are plain convolution blocks, no module inserted);
  - DeCov is computed only on the bottleneck features: they are first globally average-pooled into [B, C]
    vectors, then the in-batch covariance is computed, and the sum of squared off-diagonal elements divided by
    the number of channels C is used as the auxiliary loss (see DeCovLoss);
  - During training, forward returns (seg, L_DeCov), which adapters.AuxDecorrelationAdapter passes on as
    scores; train_cor forms the total loss L = (1 − w)·L_seg + w·L_DeCov, with w = 0.1 in the 4.4.2 experiments.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================
# DeCov Loss
# Purpose: minimize the off-diagonal covariance between features to reduce redundancy
# Input: feature vector of the U-Net bottleneck after global average pooling
# =========================================
class DeCovLoss(nn.Module):
    """
    DeCov loss (off-diagonal penalty on the in-batch channel covariance).

    Let h_n ∈ R^C be the feature vector of the n-th sample (4D inputs are globally average-pooled first) and B the batch size:
      μ = (1/B)·Σ_n h_n
      Cov_ij = (1/B)·Σ_n (h_n,i − μ_i)(h_n,j − μ_j)
      L = Σ_{i≠j} Cov_ij² / C

    Compared with the original paper, the 1/2 coefficient is omitted and the result is additionally normalized by
    the number of channels C. When B = 1, everything is 0 after centering and the loss is 0.
    """
    def __init__(self):
        super(DeCovLoss, self).__init__()

    def forward(self, x):
        """
        Args:
            x: [B, C, H, W] or [B, C]; if 4D, it is first globally average-pooled to [B, C].

        Returns:
            Scalar loss.
        """
        if x.dim() == 4:  # [B, C, H, W]
            x = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)  # [B, C, 1, 1] -> [B, C]
        
        # Centering: subtract the mean along the batch dimension
        x_mean = x.mean(dim=0, keepdim=True)  # [1, C]
        x_centered = x - x_mean  # [B, C]

        # Compute the covariance matrix (biased estimate, divided by B)
        cov = (x_centered.t() @ x_centered) / x.size(0)  # [C, B] @ [B, C] -> [C, C]

        # Sum of squared off-diagonal elements
        diag = torch.diagonal(cov)                # [C]
        cov_off_diag = cov - torch.diag(diag)     # Diagonal set to zero [C, C]
        loss = (cov_off_diag ** 2).sum() / x.size(1)  # Normalized by the number of channels, scalar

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

class UNetModel_DeCov(nn.Module):
    """
    Standard U-Net + DeCov auxiliary loss on the bottleneck.

    Args:
        in_channels: number of input image channels.
        out_channels: number of output classes (1 for binary segmentation).
        init_features: channels f of the first stage; the bottleneck has 16f channels.
    """
    def __init__(self, in_channels, out_channels, init_features):
        super(UNetModel_DeCov, self).__init__()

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

        # DeCov loss calculator (the attribute name is kept from the old code; it actually computes DeCov, not the average response)
        self.avg_response_calculator = DeCovLoss()

    def forward(self, x, inference=False):
        """
        Args:
            x: input image [N, in_channels, H, W]; H and W must be divisible by 16.
            inference: if True, return only the segmentation map and do not compute DeCov.

        Returns:
            inference=True: segmentation probability map [N, out_channels, H, W];
            inference=False: (segmentation probability map, DeCov scalar loss).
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

            # DeCov on the bottleneck features: (N, features*16, H/16, W/16) -> scalar
            r_s1 = self.avg_response_calculator(bottleneck)

            # Return the main-task (segmentation) output and the auxiliary loss
            return segmentation_output, r_s1

        return segmentation_output  # In inference mode, only the segmentation output is returned
