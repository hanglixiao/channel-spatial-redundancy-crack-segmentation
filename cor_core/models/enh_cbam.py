# -*- coding: utf-8 -*-
"""
4.4 Module enhancement comparison: CBAM embedded in the U-Net encoder.

Original paper: Woo S., Park J., Lee J.-Y., Kweon I. S. CBAM: Convolutional Block Attention Module.
ECCV, 2018.

Core idea: channel attention first (average/max pooling + shared MLP), then spatial attention (channel-wise
mean/max maps + k×k convolution), recalibrating the features along both dimensions and suppressing redundant responses.

Integration (module enhancement methods, Section 4.4.1 of the paper):
  - A CBAM module is attached after the "two 3×3 convolutions" of each of the 5 encoder stages; the decoder is unchanged;
  - No auxiliary loss (USE_COR = False); trained by train_base with the segmentation loss only;
  - Hyperparameters are passed via enh_extra: reduction (16 in 4.4.1), spatial_kernel (7).
Implementation: other_methods/module_enhancement/cbam.py.
"""
from __future__ import annotations

from .other_methods.adapters import build_enhancement_model
from .other_methods.module_enhancement.cbam import UNetModel as _UNet

USE_COR = False  # False: registered for training with train_base (no auxiliary loss)


class Model:
    """
    Model factory class: instantiation directly returns EnhancementAdapter(CBAM-U-Net) instead of a Model instance.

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
