# -*- coding: utf-8 -*-
"""
Shared components for plugging redundancy supervision into other segmentation architectures: encoder FRM hooks, Token→BCHW, output activation, result packing.

Used for Section 4.3.2 of the paper. Call chain:
    backbone_cor_model.BackboneCORModel.forward
      → backbone_cor_forward.FORWARD_REGISTRY[architecture] (reproduces the original network's forward pass layer by layer)
          → at the output of each encoder stage, EncoderCORHooks.apply is called to obtain (c_k, s_k)
      → pack_cor_output assembles a return tuple in the same format as the U-Net models
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from .FRM import FeatureRedundancyMeasure


def ensure_bchw(feat: torch.Tensor) -> torch.Tensor:
    """
    Convert features to BCHW: CNN features [B,C,H,W] are returned unchanged;
    Transformer tokens [B,N,C] (N a perfect square) are rearranged to [B,C,√N,√N].
    """
    if feat.dim() == 4:
        return feat
    if feat.dim() == 3:
        b, n, c = feat.shape
        side = int(n**0.5)
        if side * side != n:
            raise ValueError(f"Token features with N={n} cannot be reshaped into a square BCHW")
        # [B, N, C] → [B, C, N] → [B, C, √N, √N] (tokens are arranged in row-major order)
        return feat.transpose(1, 2).reshape(b, c, side, side)
    raise ValueError(f"Unsupported feature dimensions: {feat.shape}")


def apply_output_activation(logits: torch.Tensor, out_features: int) -> torch.Tensor:
    """Sigmoid for binary (out_features=1), Softmax for multi-class, consistent with the U-Net models."""
    if out_features > 1:
        return torch.softmax(logits, dim=1)
    return torch.sigmoid(logits)


class EncoderCORHooks(nn.Module):
    """
    Redundancy supervision points of the five encoder stages.

    (c, s) is computed after the output of each encoder stage; the deepest stage (stage_idx=4) applies Dropout2d after the measure.
    All five stages share the same FRM hyperparameters, consistent with the U-Net models.
    """

    NUM_STAGES = 5

    def __init__(
        self,
        num_patches=16,
        channel_pool=16,
        spatial_min_dist=2,
        dropout_prob=0.1,
    ):
        super().__init__()
        frm_kw = dict(
            num_patches=num_patches,
            channel_pool=channel_pool,
            spatial_min_dist=spatial_min_dist,
        )
        # One FRM instance per stage; FRM has no learnable parameters and only holds the buffer of distant grid-cell pair indices
        self.frms = nn.ModuleList(
            [FeatureRedundancyMeasure(**frm_kw) for _ in range(self.NUM_STAGES)]
        )
        self.dropout2d = nn.Dropout2d(p=dropout_prob)

    def apply(
        self,
        feat: torch.Tensor,
        stage_idx: int,
        calc_redundancy: bool = True,
        is_last: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Compute (c, s) for the output of encoder stage stage_idx (0..4); if is_last=True, Dropout2d is applied afterwards.

        Note: the returned features are BCHW. For Transformer-type architectures, if the caller needs to continue the
        forward pass in token form, it should use its own saved original features, or convert the return value back to
        tokens itself (see backbone_cor_forward.py).

        Returns:
            (BCHW features, c, s); c/s are None when calc_redundancy=False.
        """
        x = ensure_bchw(feat)
        c = s = None
        if calc_redundancy:
            c, s = self.frms[stage_idx](x)
        if is_last:
            x = self.dropout2d(x)
        return x, c, s


def pack_cor_output(
    out: torch.Tensor,
    cs_pairs: List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]],
    use_cor: bool,
    fuse_fn,
) -> tuple:
    """
    Assemble the training-mode return value:
      use_cor=True  → (out, scores, c1..c5, s1..s5), scores = fuse_fn(mean(c), mean(s))
      use_cor=False → (out, c1..c5, s1..s5)

    Args:
        out: activated segmentation probability map [B, K, H, W].
        cs_pairs: (c_k, s_k) of the 5 encoder stages, ordered from shallow to deep.
        use_cor: whether to output the scores that are added to the loss.
        fuse_fn: CSFusionMixin._fuse_cs_scores, i.e. α · L_C + (1 − α) · L_S.
    """
    c_vals = [p[0] for p in cs_pairs]
    s_vals = [p[1] for p in cs_pairs]
    if use_cor:
        score_c = torch.stack(c_vals).mean()
        score_s = torch.stack(s_vals).mean()
        scores = fuse_fn(score_c, score_s)
        return (out, scores, *c_vals, *s_vals)
    return (out, *c_vals, *s_vals)
