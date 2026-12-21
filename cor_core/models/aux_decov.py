# -*- coding: utf-8 -*-
"""
4.4 Auxiliary supervision comparison: DeCov (sum of squared off-diagonal covariance elements after global average pooling of the bottleneck features).

Original paper: Cogswell M., Ahmed F., Girshick R., Zitnick L., Batra D. Reducing Overfitting in Deep
Networks by Decorrelating Representations. ICLR, 2016.

Core idea: estimate the covariance matrix of the representations over a mini-batch and penalize its off-diagonal
elements, decorrelating different units and reducing redundancy.

Integration (auxiliary supervision methods, Section 4.4.2 of the paper):
  - Standard U-Net with no module inserted; only computed on the bottleneck features:
    L_DeCov = Σ_{i≠j} Cov_ij² / C (Cov is the in-batch covariance of the [B, C] vectors after GAP);
  - USE_COR = True, trained by train_cor: L = (1 − w)·L_seg + w·L_DeCov, with w = 0.1 in the 4.4.2 experiments.
Implementation: other_methods/auxiliary_supervision/DeCov.py.
"""
from __future__ import annotations

from .other_methods.adapters import build_aux_model
from .other_methods.auxiliary_supervision.DeCov import UNetModel_DeCov as _UNet

USE_COR = True  # True: registered for training with train_cor; scores = L_DeCov is added to the total loss


class Model:
    """
    Model factory class: instantiation directly returns AuxDecorrelationAdapter(DeCov-U-Net) instead of a Model instance.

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
