# -*- coding: utf-8 -*-
"""
4.4 Module enhancement comparison: LAR (lightweight attention-guided redundancy reuse) embedded in the U-Net encoder.

Original paper:
  Hu X., Xu S., Jing L., 2023. Lightweight attention-guided redundancy-reuse network for
  real-time semantic segmentation. IET Image Processing 17 (9): 2649–2658.
  https://doi.org/10.1049/ipr2.12816
This project only takes the MAR module (simplified version) from the encoder of the original paper and does not use the EAF module of the decoder.

Core idea: following Ghost's cheap-operation idea, a 1×1 convolution produces a small number of primary features and a
depthwise convolution generates similar features; two branches (strip depthwise / 3×3 depthwise) extract directional
context and local details respectively; the result is concatenated with the input features for reuse, channel-shuffled,
and projected by a 1×1 convolution. This project implements a simplified MAR module (no dilated convolution, no SE).

Integration (module enhancement methods, Section 4.4.1 of the paper):
  - Encoder stage 1 keeps standard convolutions; in stages 2-5 (enc2..enc4 and the bottleneck) the two 3×3 convolutions
    are replaced by the MAR module; the decoder is unchanged;
  - No auxiliary loss (USE_COR = False); trained by train_base with the segmentation loss only;
  - Hyperparameters are passed via enh_extra: ghost_ratio (0.5 in 4.4.1), groups_shuffle (2).
Implementation: other_methods/module_enhancement/LAR.py.
"""
from __future__ import annotations

from .other_methods.adapters import build_enhancement_model
from .other_methods.module_enhancement.LAR import UNetModel as _UNet

USE_COR = False  # False: registered for training with train_base (no auxiliary loss)


class Model:
    """
    Model factory class: instantiation directly returns EnhancementAdapter(LAR-U-Net) instead of a Model instance.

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
