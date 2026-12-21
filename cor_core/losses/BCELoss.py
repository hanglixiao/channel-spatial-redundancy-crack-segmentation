# -*- coding: utf-8 -*-
"""
Binary cross-entropy loss (BCE). Requires y_pred to be already in [0,1] (the last layer of the network has a Sigmoid).

  BCE = −mean[ y·log(p) + (1 − y)·log(1 − p) ]

Computed per pixel and then averaged over the whole batch. One of the segmentation losses compared in Section 4.3.1.
"""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class BCELoss(nn.Module):
    """Binary cross-entropy, no hyperparameters; for binary segmentation only (single-channel output)."""

    def __init__(self):
        super(BCELoss, self).__init__()

    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred: [B, 1, H, W] probabilities, values in (0, 1).
            y_true: same shape, values 0/1.
        """
        # Note: no Sigmoid is applied here, to avoid double activation
        return F.binary_cross_entropy(y_pred, y_true)
