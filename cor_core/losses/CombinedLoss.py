# -*- coding: utf-8 -*-
"""
Combined loss: BCE + Dice
====================

Each term weighs 0.5 by default. BCE constrains pixel-level probabilities and Dice constrains the overall overlap;
the two are complementary and are commonly used for small-object segmentation such as medical images or cracks.

  L = w_bce · BCE + w_dice · (1 − Dice)

The Dice part is the same as the binary branch of DiceLoss (statistics over the whole batch, smoothing term 1e-5).
Denoted Dice+BCE in Section 4.3.1; this combination is used as the default loss in nnU-Net (Isensee et al., 2021).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedLoss(nn.Module):
    """
    Args:
        weight_bce: weight of the BCE term, default 0.5.
        weight_dice: weight of the Dice term, default 0.5.
    """

    def __init__(self, weight_bce=0.5, weight_dice=0.5):
        super(CombinedLoss, self).__init__()
        self.weight_bce = weight_bce
        self.weight_dice = weight_dice

    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred: [B, 1, H, W] probabilities, values in (0, 1).
            y_true: same shape, values 0/1.
        """
        bce_loss = F.binary_cross_entropy(y_pred, y_true)

        # soft Dice
        smooth = 1e-5
        intersection = torch.sum(y_pred * y_true)
        union = torch.sum(y_pred) + torch.sum(y_true)
        dice_loss = 1 - (2 * intersection + smooth) / (union + smooth)

        return self.weight_bce * bce_loss + self.weight_dice * dice_loss
