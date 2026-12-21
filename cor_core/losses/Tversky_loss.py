# -*- coding: utf-8 -*-
"""
Tversky Loss
============

The Tversky index is a generalisation of Dice that can adjust the penalties for false positives (FP) and false negatives (FN) independently:
  TI = TP / (TP + α·FP + β·FN)
  Loss = 1 - TI

Default α=0.3, β=0.7 → missed detections (FN) are penalised more heavily, suitable for crack scenarios where "over-detection is preferable to missed detection".

Source: Salehi et al., 2017, Tversky loss function for image segmentation using 3D fully
convolutional deep networks. With α = β = 0.5 it reduces to Dice Loss.
TP / FP / FN are computed from probabilities (soft) and summed over all pixels of the whole batch. One of the segmentation losses compared in Section 4.3.1.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Tversky_loss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7):
        """
        Args:
            alpha: false-positive penalty coefficient
            beta: false-negative penalty coefficient
        """
        super(Tversky_loss, self).__init__()
        self.alpha = alpha
        self.beta = beta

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
        return 1 - tversky_index
