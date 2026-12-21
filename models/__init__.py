# -*- coding: utf-8 -*-
"""models package: unified model registration and loading.

This package contains the ten original segmentation networks used in Section 4.3.2 of the paper,
"Applicability to different network architectures"
(FCN-8s, DeepLabv3+, PSPNet, U-Net++, SegNet, TransUNet, Attention U-Net,
Swin-UNet, VM-UNet, Mask2Former). Each file exposes a unified entry class Model:
input [B, in_features, H, W], output un-activated logits [B, out_features, H, W].

Only the registry and configuration helpers from registry.py are exported here
(architecture key -> file + default hyperparameters).
Integration of the CS redundancy constraint (taking features from 5 encoder stages and computing
channel/spatial redundancy) is done in cor_core/models/backbone_cor_model.py and
backbone_cor_forward.py; the network architectures in this package are not modified in any way.
"""

from .registry import MODEL_REGISTRY, build_model_config, get_default_config, list_model_names, resolve_model_file

__all__ = [
    "MODEL_REGISTRY",
    "build_model_config",
    "get_default_config",
    "list_model_names",
    "resolve_model_file",
]
