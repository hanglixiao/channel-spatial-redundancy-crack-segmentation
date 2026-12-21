# -*- coding: utf-8 -*-
"""
Focal Tversky Loss
==================

Adds a focal exponent on top of the Tversky Loss:
  FTL = (1 - TI)^γ

TI is defined as in Tversky_loss.py (default α=0.3, β=0.7).

Source: Abraham and Khan, 2019, A novel focal Tversky loss function with improved attention
U-Net for lesion segmentation. Note that the original paper writes (1 − TI)^{1/γ}; this implementation uses γ directly as the exponent,
with default γ = 4/3, i.e. an exponent of 4/3. With an exponent greater than 1, cases where TI is already high (small loss) are further suppressed,
and the gradient is relatively concentrated on the hard cases with low TI. One of the segmentation losses compared in Section 4.3.1.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Focal_tversky_loss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, gamma=4 / 3):
        """
        Args:
            alpha: false-positive penalty coefficient
            beta: false-negative penalty coefficient
            gamma: focal exponent
        """
        super(Focal_tversky_loss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, predicted, target):
        """
        Args:
            predicted: [B, 1, H, W] probabilities, values in (0, 1).
            target: same shape, values 0/1.
        """
        tp = torch.sum(predicted * target)          # soft true positives
        fp = torch.sum(predicted * (1 - target))    # soft false positives
        fn = torch.sum((1 - predicted) * target)    # soft false negatives
        tversky_index = (tp + 1e-5) / (
            tp + self.alpha * fp + self.beta * fn + 1e-5
        )
        return (1 - tversky_index) ** self.gamma
