# -*- coding: utf-8 -*-
"""
Baseline U-Net (base)
=====================

Trained with the segmentation loss only; during training c/s of every stage are still returned for logging curves, but are not added to the loss.
"""
from __future__ import annotations

from .unet_cor import UNetCOR


class Model(UNetCOR):
    """Baseline: same constructor arguments as UNetCOR; use_cor_loss=False in the registry, trained by train_base."""

    def forward(self, x, inference=False):
        """
        Args:
            x: [N, C_in, H, W].
            inference: if True, only the segmentation probability map is returned.

        Returns:
            inference=True: out [N, K, H, W];
            otherwise an 11-tuple (out, c1..c5, s1..s5), which train_base unpacks in this order to log curves.
        """
        out, cs, ss = self._forward_features(x, inference)
        if inference:
            return out
        return (out, *cs, *ss)
