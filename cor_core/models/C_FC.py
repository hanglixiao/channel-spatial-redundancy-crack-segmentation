# -*- coding: utf-8 -*-
"""
Baseline + C (c): constrains channel redundancy only
================================

  scores = mean(c1, ..., c5)

Spatial redundancy s_k is still returned for logging and does not enter the loss.
"""
from __future__ import annotations

import torch

from .unet_cor import UNetCOR


class Model(UNetCOR):
    """Channel constraint only (C in ablation 4.1.2); same constructor arguments as UNetCOR, trained by train_cor."""

    def forward(self, x, inference=False):
        """
        Returns:
            inference=True: out [N, K, H, W];
            otherwise a 12-tuple (out, scores, c1..c5, s1..s5), where scores is the auxiliary term added to the total loss.
        """
        out, cs, ss = self._forward_features(x, inference)
        if inference:
            return out
        # 5 0-dim tensors → [5] → mean
        scores = torch.stack(cs).mean()
        return (out, scores, *cs, *ss)
