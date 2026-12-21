# -*- coding: utf-8 -*-
"""
4.4 Module enhancement comparison: SCC (SCConv, Li et al., CVPR 2023) embedded in the U-Net encoder.

Original paper: Li J., Wen Y., He L. SCConv: Spatial and Channel Reconstruction Convolution for
Feature Redundancy. CVPR, 2023.

Core idea: the Spatial Reconstruction Unit (SRU) separates information-rich/information-poor features by the GroupNorm
scaling factors and cross-reconstructs them, suppressing spatial redundancy; the Channel Reconstruction Unit (CRU)
splits the channels by ratio, applies a rich transform and a cheap transform respectively, and fuses them adaptively,
suppressing channel redundancy.

Integration (module enhancement methods, Section 4.4.1 of the paper):
  - The two 3×3 convolutions of each encoder stage (5 stages) are followed by the Spatial Reconstruction Unit SRU and
    the Channel Reconstruction Unit CRU; the decoder is unchanged;
  - No auxiliary loss (USE_COR = False); trained by train_base with the segmentation loss only;
  - Hyperparameters are passed via enh_extra: alpha=0.5, squeeze_radio=2, group_size=2, group_kernel_size=3,
    group_num=4, gate_treshold=0.5 (values used in the 4.4.1 experiments).
Implementation: other_methods/module_enhancement/scc.py.
"""
from __future__ import annotations

from .other_methods.adapters import build_enhancement_model
from .other_methods.module_enhancement.scc import UNetModel as _UNet

USE_COR = False  # False: registered for training with train_base (no auxiliary loss)


class Model:
    """
    Model factory class: instantiation directly returns EnhancementAdapter(SCConv-U-Net) instead of a Model instance.

    Args:
        in_features: number of input image channels.
        out_features: number of output classes.
        init_features: channels of the first stage.
        **kwargs: other arguments passed in by build_model; only enh_extra is used.

    Returns:
        An EnhancementAdapter instance.
    """
    def __new__(cls, in_features, out_features, init_features, **kwargs):
        return build_enhancement_model(
            _UNet, in_features, out_features, init_features, **kwargs
        )
