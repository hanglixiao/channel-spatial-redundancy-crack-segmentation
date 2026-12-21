# -*- coding: utf-8 -*-
"""
4.4 Auxiliary supervision comparison: MFD (multi-stage feature decorrelation, Zhu et al., arXiv:2308.12880).

Core idea: penalize the off-diagonal terms of the inter-channel Pearson correlation on multiple encoder stages,
decorrelating the channels of each stage.

For each of the five encoder stages (enc1-enc4 and the bottleneck), the squared off-diagonal channel Pearson
correlations are computed and averaged, and the stage-wise results are summed as the auxiliary loss.

Integration (auxiliary supervision methods, Section 4.4.2 of the paper):
  - Standard U-Net with no module inserted; single stage L_k = Σ_{i≠j} F_ij² / (C(C−1)) (the mean is computed along
    the batch dimension, and the correlation is computed over batch and spatial positions), L_MFD = Σ_{k=1..5} L_k;
  - USE_COR = True, trained by train_cor: L = (1 − w)·L_seg + w·L_MFD, with w = 0.1 in the 4.4.2 experiments.
Implementation: other_methods/auxiliary_supervision/MFDLoss.py.
"""
from __future__ import annotations

from .other_methods.adapters import build_aux_model
from .other_methods.auxiliary_supervision.MFDLoss import UNetModel_MFD as _UNet

USE_COR = True  # True: registered for training with train_cor; scores = L_MFD is added to the total loss


class Model:
    """
    Model factory class: instantiation directly returns AuxDecorrelationAdapter(MFD-U-Net) instead of a Model instance.

    Args:
        in_features: number of input image channels.
        out_features: number of output classes.
        init_features: channels of the first stage.
        **kwargs: other arguments passed in by build_model, all ignored.

    Returns:
        An AuxDecorrelationAdapter instance.
    """
    def __new__(cls, in_features, out_features, init_features, **kwargs):
        return build_aux_model(
            _UNet, in_features, out_features, init_features, **kwargs
        )
