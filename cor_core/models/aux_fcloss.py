# -*- coding: utf-8 -*-
"""
4.4 Auxiliary supervision comparison: FC-Loss + Dropout (Zhang et al., Autom. Constr. 2025).

Original paper: Zhang et al. Deep Learning for Crack Segmentation: Redundant-to-Effective Feature
Transformation. Automation in Construction, 2025.

Core idea: the mean inter-channel |Pearson| correlation measures the redundancy of each stage and is used as a
deep-supervision loss; together with bottleneck Dropout it transforms redundant features into effective features.

For each encoder stage the mean absolute Pearson correlation between channels is computed; the terms are summed with
weights learned by a fully connected layer, and Dropout is added at the bottleneck. Total loss L = (1 − w)·L_seg + w·L_FC.
  - r (fcloss_factor): reduction factor of the fully connected layer, hidden = 5 // r; this work uses r = 4
  - p (dropout_prob): bottleneck Dropout probability

Integration (auxiliary supervision methods, Section 4.4.2 of the paper):
  - Standard U-Net with supervision points enc1..enc4 and the bottleneck; L_FC = Σ_k λ_k·FC_k (λ is learned by a 1×1 convolution weight network);
  - USE_COR = True, trained by train_cor; in the 4.4.2 experiments w = 0.1, r = 4, p = 0.1.
Implementation: other_methods/auxiliary_supervision/FCLoss.py.
"""
from __future__ import annotations

from .other_methods.adapters import build_aux_model
from .other_methods.auxiliary_supervision.FCLoss import UNetModel_FCLoss as _UNet

USE_COR = True  # True: registered for training with train_cor; scores = L_FC is added to the total loss


class Model:
    """
    Model factory class: instantiation directly returns AuxDecorrelationAdapter(FC-Loss-U-Net) instead of a Model instance.

    Args:
        in_features: number of input image channels.
        out_features: number of output classes.
        init_features: channels of the first stage.
        **kwargs: other arguments passed in by build_model; fcloss_factor (default 4) and
            dropout_prob (default 0.1) are used, the rest is ignored.

    Returns:
        An AuxDecorrelationAdapter instance.
    """
    def __new__(cls, in_features, out_features, init_features, **kwargs):
        factor = int(kwargs.get("fcloss_factor", 4))
        dropout_prob = float(kwargs.get("dropout_prob", 0.1))

        # Factory closure: fixes factor / dropout_prob to fit the (in, out, init) calling convention of build_aux_model
        def _factory(in_c, out_c, init_f):
            return _UNet(
                in_c,
                out_c,
                init_f,
                factor=factor,
                dropout_prob=dropout_prob,
            )

        return build_aux_model(
            _factory, in_features, out_features, init_features, **kwargs
        )
