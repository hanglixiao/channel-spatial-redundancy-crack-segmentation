# -*- coding: utf-8 -*-
"""
4.4 Auxiliary supervision comparison: SCD (Stochastic Channel Decorrelation, Guo et al., 2018).

Original paper: Guo J. et al. Stochastic Channel Decorrelation Network and Its Application to
Visual Tracking. 2018.

Core idea: in each pass a random subset of channels is drawn and the off-diagonal elements of their covariance are
penalized, achieving channel decorrelation at low cost.

After randomly drawing a subset of channels at the bottleneck, the sum of squared off-diagonal covariance elements is
computed as the auxiliary loss.
  - sample_ratio (scd_sample_ratio): random sampling ratio of the bottleneck channels, default 0.5
  - The original paper uses L = α·L_task + β·L_scd (α=1, β=2); converted to the (1 − w)/w form this gives w = 2/3

Integration (auxiliary supervision methods, Section 4.4.2 of the paper):
  - Standard U-Net with no module inserted; L_SCD is computed only on the bottleneck features;
  - USE_COR = True, trained by train_cor: L = (1 − w)·L_seg + w·L_SCD, with w = 2/3 in the 4.4.2 experiments.
Implementation: other_methods/auxiliary_supervision/SCDLoss.py.
"""
from __future__ import annotations

from .other_methods.adapters import build_aux_model
from .other_methods.auxiliary_supervision.SCDLoss import UNetModel_SCD as _UNet

USE_COR = True  # True: registered for training with train_cor; scores = L_SCD is added to the total loss


class Model:
    """
    Model factory class: instantiation directly returns AuxDecorrelationAdapter(SCD-U-Net) instead of a Model instance.

    Args:
        in_features: number of input image channels.
        out_features: number of output classes.
        init_features: channels of the first stage.
        **kwargs: other arguments passed in by build_model; scd_sample_ratio (default 0.5) is used, the rest is ignored.

    Returns:
        An AuxDecorrelationAdapter instance.
    """
    def __new__(cls, in_features, out_features, init_features, **kwargs):
        sample_ratio = float(kwargs.get("scd_sample_ratio", 0.5))

        # Factory closure: fixes sample_ratio to fit the (in, out, init) calling convention of build_aux_model
        def _factory(in_c, out_c, init_f):
            return _UNet(in_c, out_c, init_f, sample_ratio=sample_ratio)

        return build_aux_model(
            _factory, in_features, out_features, init_features, **kwargs
        )
