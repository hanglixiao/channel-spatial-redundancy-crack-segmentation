# -*- coding: utf-8 -*-
"""
4.4 Module enhancement comparison: Ghost module embedded in the U-Net encoder.

Original paper: Han K., Wang Y., Tian Q., Guo J., Xu C., Xu C. GhostNet: More Features from Cheap
Operations. CVPR, 2020.

Core idea: a small number of ordinary convolutions generate intrinsic features, and cheap depthwise convolutions
derive the remaining (redundant "ghost") features, obtaining the same number of channels at lower cost.

Integration (module enhancement methods, Section 4.4.1 of the paper):
  - Encoder stage 1 keeps standard convolutions; in stages 2-5 (enc2..enc4 and the bottleneck) the two 3×3
    convolutions are replaced by two GhostConv (1×1 primary + depthwise cheap operation); the decoder is unchanged;
  - No auxiliary loss (USE_COR = False); trained by train_base with the segmentation loss only;
  - Hyperparameters are passed via enh_extra: ghost_ratio (2 in 4.4.1), ghost_dw_size (3).
Implementation: other_methods/module_enhancement/Ghost.py.
"""
from __future__ import annotations

from .other_methods.adapters import build_enhancement_model
from .other_methods.module_enhancement.Ghost import UNetModel as _UNet

USE_COR = False  # False: registered for training with train_base (no auxiliary loss)


class Model:
    """
    Model factory class: instantiation directly returns EnhancementAdapter(Ghost-U-Net) instead of a Model instance.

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
