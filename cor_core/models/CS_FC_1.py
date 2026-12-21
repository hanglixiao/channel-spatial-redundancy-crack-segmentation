# -*- coding: utf-8 -*-
"""
Baseline + CS (cs, the proposed method, Proposed): channel–spatial (CS) redundancy constraint (Section 2.2 of the paper)
=========================================================================

  L_C  = mean(c1, ..., c5)
  L_S  = mean(s1, ..., s5)
  L_CS = α · L_C + (1 − α) · L_S          α ∈ [0, 1], the weight of the channel branch

The total training loss is combined by train_cor: L = (1 − w) · L_seg + w · L_CS.
"""
from __future__ import annotations

import torch

from .unet_cor import UNetCOR


class CSFusionMixin:
    """
    Linear CS fusion (shared by the cs models of U-Net and the other backbones).

    Provided as a Mixin so that the cs versions of the other backbones in 4.3.2 (backbone_cor_model.py) can reuse the same fusion formula.
    The fusion acts directly on the raw L_C and L_S (no normalisation or moving average).
    """

    def _init_cs_fuse(self, cs_fuse_alpha=0.5):
        """Store and validate α; in this work α is selected from {0.3, 0.4, 0.5, 0.6, 0.7} by validation-set IoU."""
        self.cs_fuse_alpha = float(cs_fuse_alpha)
        if not (0.0 <= self.cs_fuse_alpha <= 1.0):
            raise ValueError(f"cs_fuse_alpha must be in [0,1], got {cs_fuse_alpha}")

    def _fuse_cs_scores(self, score_c: torch.Tensor, score_s: torch.Tensor) -> torch.Tensor:
        """L_CS = α · L_C + (1 − α) · L_S; inputs and output are all 0-dim tensors."""
        alpha = self.cs_fuse_alpha
        return alpha * score_c + (1.0 - alpha) * score_s

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Existing weight files may contain the buffers ema_c / ema_s, which take no part in the computation; ignore them when loading
        for k in ("ema_c", "ema_s"):
            state_dict.pop(prefix + k, None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class Model(CSFusionMixin, UNetCOR):
    """
    The proposed method (U-Net + CS redundancy constraint), trained by train_cor.

    Args:
        The first 7 arguments are the same as UNetCOR.
        cs_fuse_alpha: channel-branch weight α ∈ [0, 1].
    """

    def __init__(
        self,
        in_features,
        out_features,
        init_features,
        dropout_prob=0.1,
        num_patches=16,
        channel_pool=16,
        spatial_min_dist=2,
        cs_fuse_alpha=0.5,
    ):
        super().__init__(
            in_features,
            out_features,
            init_features,
            dropout_prob=dropout_prob,
            num_patches=num_patches,
            channel_pool=channel_pool,
            spatial_min_dist=spatial_min_dist,
        )
        self._init_cs_fuse(cs_fuse_alpha)

    def forward(self, x, inference=False):
        """
        Returns:
            inference=True: out [N, K, H, W];
            otherwise a 12-tuple (out, L_CS, c1..c5, s1..s5); train_cor takes [1] into the total loss,
            and takes [2:7] and [7:12] to log the per-stage redundancy curves.
        """
        out, cs, ss = self._forward_features(x, inference)
        if inference:
            return out
        # L_C = mean(c1..c5), L_S = mean(s1..s5), then fused with α
        scores = self._fuse_cs_scores(torch.stack(cs).mean(), torch.stack(ss).mean())
        return (out, scores, *cs, *ss)
