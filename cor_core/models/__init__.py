# -*- coding: utf-8 -*-
"""
Model factory
========

MODEL_REGISTRY: model name → (Model class, use_cor_loss). With use_cor_loss=True the model is trained by train_cor
(the total loss includes the auxiliary term), otherwise by train_base (segmentation loss only).

  U-Net ablation (4.1): base / c / s / cs
  Ten architectures (4.3.2): {fcn8s, deeplabv3, pspnet, unetpp, att_unet, transunet,
                     swinunet, vmunet, mask2former, segnet}_{base, cs}
  Module enhancement (4.4): enh_se / enh_lar / enh_ghost / enh_scc / enh_cbam
  Auxiliary supervision (4.4): aux_decov / aux_scd / aux_mfd / aux_fcloss
"""
from __future__ import annotations

import inspect
from typing import List

from . import (
    aux_decov,
    aux_fcloss,
    aux_mfd,
    aux_scd,
    enh_cbam,
    enh_ghost,
    enh_lar,
    enh_scc,
    enh_se,
)
from .backbone_cor_model import register_all_backbone_cor_models
from .base import Model as BaseModel
from .C_FC import Model as CModel
from .CS_FC_1 import Model as CSModel
from .S_FC import Model as SModel

# The four U-Net ablation models: base uses only the segmentation loss, c / s / cs need the auxiliary loss
MODEL_REGISTRY = {
    "base": (BaseModel, False),
    "c": (CModel, True),
    "s": (SModel, True),
    "cs": (CSModel, True),
}
# 4.4 comparison methods: the registered name is the module file name (e.g. enh_se); whether train_cor is used is decided by each module's USE_COR
for _mod in (enh_se, enh_lar, enh_ghost, enh_scc, enh_cbam,
             aux_decov, aux_scd, aux_mfd, aux_fcloss):
    MODEL_REGISTRY[_mod.__name__.rsplit(".", 1)[-1]] = (_mod.Model, _mod.USE_COR)

# 4.3.2 ten architectures × {base, cs}, 20 entries in total, see backbone_cor_model.py
register_all_backbone_cor_models(MODEL_REGISTRY)


def list_available_models() -> List[str]:
    """Return all registered model names (in alphabetical order)."""
    return sorted(MODEL_REGISTRY.keys())


def build_model(name: str, **kwargs):
    """
    Build a model by name.

    Common kwargs:
      in_features / out_features / init_features / dropout_prob
      num_patches       — total number of grid cells in the spatial branch (16 → 4×4)
      channel_pool      — pooling side length of the channel branch (16 → 16×16)
      spatial_min_dist  — minimum Chebyshev distance of the spatial branch (2 = 8-neighbourhood excluded)
      cs_fuse_alpha     — CS fusion coefficient α (cs models only)
      backbone_extra    — 4.3.2 architecture hyperparameters (e.g. img_size, variant)
      enh_extra         — 4.4 module enhancement hyperparameters
      fcloss_factor / scd_sample_ratio — 4.4 FC-Loss / SCD hyperparameters

    Arguments not accepted by the constructor are ignored.

    Returns:
        (model, use_cor_loss)
    """
    key = name.lower().strip()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}, available: {list_available_models()}")
    cls, use_cor_loss = MODEL_REGISTRY[key]

    # Arguments shared by all models; the paper defaults are used when not given
    params = {
        "in_features": kwargs.get("in_features", 3),
        "out_features": kwargs.get("out_features", 1),
        "init_features": kwargs.get("init_features", 32),
        "dropout_prob": kwargs.get("dropout_prob", 0.1),
        "num_patches": kwargs.get("num_patches", 16),
        "channel_pool": kwargs.get("channel_pool", 16),
        "spatial_min_dist": kwargs.get("spatial_min_dist", 2),
    }
    # Optional arguments: passed only when given explicitly, leaving the defaults to each model's constructor
    for opt in ("cs_fuse_alpha", "backbone_extra", "enh_extra"):
        if kwargs.get(opt) is not None:
            params[opt] = kwargs[opt]
    if key.startswith("aux_"):
        for opt in ("fcloss_factor", "scd_sample_ratio"):
            if kwargs.get(opt) is not None:
                params[opt] = kwargs[opt]

    # If the constructor has no **kwargs, filter out the arguments it does not recognise;
    # classes with **kwargs (e.g. the 4.3.2 backbone wrappers) forward extra arguments to the original network, so no extra arguments may be passed here
    sig = inspect.signature(cls)
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        params = {k: v for k, v in params.items() if k in sig.parameters}
    return cls(**params), use_cor_loss
