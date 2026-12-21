# -*- coding: utf-8 -*-
"""
Focal Loss
==========

Reduces the weight of "easy-to-classify samples" on top of BCE:
  FL = α * (1 - p_t)^γ * BCE

In the crack task the background dominates, and Focal helps concentrate the gradient on hard boundaries.

Source: Lin et al., 2017, Focal Loss for Dense Object Detection.
p_t is the predicted probability of the true class (p_t = p when the label is 1, p_t = 1 − p when it is 0),
obtained as p_t = exp(−BCE). This implementation multiplies positive and negative pixels by the same constant α,
instead of using 1 − α for negative samples as in the original paper. One of the segmentation losses compared in Section 4.3.1.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        """
        Args:
            alpha: positive/negative sample balancing coefficient
            gamma: focusing parameter; the larger it is, the more attention is paid to hard samples
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, predicted, target):
        """
        Args:
            predicted: [N,1,H,W], values in [0,1]
            target: same shape, values 0/1

        Returns:
            0-dim tensor, the per-pixel Focal loss averaged over the batch.
        """
        # Per-pixel BCE, same shape as the input
        bce_loss = F.binary_cross_entropy(predicted, target, reduction="none")
        pt = torch.exp(-bce_loss)  # prediction confidence
        # (1 − p_t)^γ: the weight of easy pixels (p_t → 1) tends to 0
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()
