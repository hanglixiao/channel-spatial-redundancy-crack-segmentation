# -*- coding: utf-8 -*-
"""
4.4 Module enhancement comparison: SE (Squeeze-and-Excitation) embedded in the U-Net encoder.

Original paper: Hu J., Shen L., Sun G. Squeeze-and-Excitation Networks. CVPR, 2018.

Core idea: global average pooling gives a channel descriptor, a bottleneck MLP + Sigmoid produces channel weights,
and the features are recalibrated channel-wise, suppressing redundant channels.

Integration (module enhancement methods, Section 4.4.1 of the paper):
  - An SE module is attached after the "two 3×3 convolutions" of each of the 5 encoder stages (enc1..enc4 and the
    bottleneck); the decoder is unchanged;
  - No auxiliary loss (USE_COR = False); trained by train_base with the segmentation loss only;
  - Hyperparameters are passed via enh_extra: reduction (16 in the 4.4.1 experiments).
Implementation: other_methods/module_enhancement/se.py.
"""
from __future__ import annotations

from .other_methods.adapters import build_enhancement_model
from .other_methods.module_enhancement.se import UNetModel as _UNet

USE_COR = False  # False: registered for training with train_base (no auxiliary loss)


class Model:
    """
    Model factory class: instantiation directly returns EnhancementAdapter(SE-U-Net) instead of a Model instance.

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
