# -*- coding: utf-8 -*-
"""
Dice Loss
=========

Dice = 2*|P∩T| / (|P|+|T|), the loss is 1 - Dice.
For crack segmentation with sparse foreground pixels it is usually more stable than plain BCE.

Soft Dice is used here: P is the predicted probability rather than the binarised result, so it is differentiable.
A smoothing term 1e-5 is added to both the numerator and the denominator to avoid division by zero when prediction and label are all 0.
The segmentation loss L_seg of the main experiments in this work.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Soft Dice loss, no hyperparameters."""

    def __init__(self):
        super(DiceLoss, self).__init__()

    def forward(self, predicted, target):
        """
        Args:
            predicted: probability map, binary [B, 1, H, W] (Sigmoid output) or multi-class [B, C, H, W] (Softmax output).
            target: same shape as predicted, 0/1 for binary, one-hot for multi-class.

        Returns:
            0-dim tensor, 1 − Dice.
        """
        # Binary [B,1,H,W]: overall soft Dice
        # Multi-class [B,C,H,W]: soft Dice per class, then macro-averaged (background included)
        if predicted.dim() == 4 and predicted.size(1) > 1:
            # Sum over the batch and spatial dimensions, keeping the class dimension → [C]
            dims = (0, 2, 3)
            intersection = torch.sum(predicted * target, dim=dims)
            union = torch.sum(predicted, dim=dims) + torch.sum(target, dim=dims)
            dice = (2.0 * intersection + 1e-5) / (union + 1e-5)
            return 1.0 - dice.mean()

        # Binary: all pixels of the whole batch are counted together
        intersection = torch.sum(predicted * target)
        union = torch.sum(predicted) + torch.sum(target)
        dice = (2.0 * intersection + 1e-5) / (union + 1e-5)
        return 1 - dice
