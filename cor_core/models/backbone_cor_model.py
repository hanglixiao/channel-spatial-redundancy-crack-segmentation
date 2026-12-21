# -*- coding: utf-8 -*-
"""
Section 4.3.2 of the paper: plugging redundancy supervision into ten segmentation architectures
=====================================

Each architecture has its original implementation under models/; this module only inserts FRM hooks at the five
levels of its encoder (see backbone_cor_forward.py), while the decoder and segmentation head keep the original structure.
Each architecture registers two model keys: {key}_base (segmentation loss only) and {key}_cs (segmentation loss + CS loss).
"""
from __future__ import annotations

import importlib
import inspect
from typing import Any, Dict, Type

import torch.nn as nn

from models.registry import get_default_config

from .backbone_cor import EncoderCORHooks
from .backbone_cor_forward import FORWARD_REGISTRY
from .CS_FC_1 import CSFusionMixin

# Experiment key (model name prefix) → models/registry.py key
BACKBONE_REGISTRY_KEYS: Dict[str, str] = {
    "fcn8s": "fcn8s",
    "deeplabv3": "deeplabv3plus",
    "pspnet": "pspnet",
    "unetpp": "unetpp",
    "att_unet": "attention_unet",
    "transunet": "transunet",
    "swinunet": "swinunet",
    "vmunet": "vmunet",
    "mask2former": "mask2former",
    "segnet": "segnet",
}

# registry key → Python module path (the Model class is imported dynamically)
_BACKBONE_MODULES: Dict[str, str] = {
    "fcn8s": "models.FCN_8s",
    "deeplabv3plus": "models.deeplab",
    "pspnet": "models.PSP_net",
    "unetpp": "models.U_net_2",
    "attention_unet": "models.Attention_Unet",
    "transunet": "models.Transunet",
    "swinunet": "models.SwinUNet",
    "vmunet": "models.VMUNet",
    "mask2former": "models.Mask2Former",
    "segnet": "models.Segnet",
}

# Default hyperparameters of each architecture (overridden by BACKBONE_EXTRA in the experiment scripts)
BACKBONE_EXTRA_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "fcn8s": {
        "init_features": 64,
    },
    "deeplabv3plus": {
        "pretrained": False,      # randomly initialised ResNet50, trained from scratch like the other architectures
    },
    "pspnet": {
        "backbone": "resnet50",
        "pretrained": False,
        "output_stride": 8,
    },
    "unetpp": {
        "init_features": 32,
    },
    "attention_unet": {
        "init_features": 32,
    },
    "transunet": {
        "init_features": 64,
        "features": 64,
        "img_size": 256,          # pos_embed and the number of tokens depend on the input resolution
        "patch_size": 16,
        "transformer_dim": 512,
        "transformer_layers": 8,
        "transformer_heads": 8,
    },
    "swinunet": {
        "variant": "T",           # Tiny: embed_dim=96, depths=(2,2,2,2)
        "img_size": 256,
        "patch_size": 4,
        "window_size": 8,
    },
    "vmunet": {
        "variant": "T",           # Tiny: embed_dim=96, depths=(2,2,2,2)
        "img_size": 256,
        "patch_size": 4,
        "d_state": 16,            # state dimension of the selective scan
    },
    "mask2former": {
        "variant": "T",
        "base": 64,
        "hidden_dim": 256,
        "num_queries": 20,
        "num_decoder_layers": 6,
        "num_heads": 8,
    },
    "segnet": {
        "init_features": 32,
    },
}


def _import_backbone_class(registry_key: str):
    """Import the corresponding module under models/ on demand and return its Model class (lazy import: unused architectures are not loaded)."""
    mod = importlib.import_module(_BACKBONE_MODULES[registry_key])
    return mod.Model


def _filter_ctor_kwargs(cls, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only the arguments accepted by the target Model.__init__."""
    params = inspect.signature(cls.__init__).parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_varkw:
        return dict(cfg)
    return {k: v for k, v in cfg.items() if k in params}


def _build_raw_backbone(
    registry_key: str,
    in_features: int,
    out_features: int,
    init_features: int,
    extra: Dict,
):
    """registry defaults + BACKBONE_EXTRA_DEFAULTS + user extra → instantiate the original segmentation architecture."""
    cls = _import_backbone_class(registry_key)
    # Configuration priority: registry defaults < defaults in this file < extra passed in by the experiment script
    cfg = dict(get_default_config(registry_key))
    cfg.update(BACKBONE_EXTRA_DEFAULTS.get(registry_key, {}))
    cfg.update(extra or {})
    cfg["in_features"] = in_features
    cfg["out_features"] = out_features
    # Architectures use different parameter names for input/output channels; fill in the aliases according to the constructor signature
    sig_params = inspect.signature(cls.__init__).parameters
    if "num_classes" in sig_params:
        cfg["num_classes"] = out_features
    if "in_channels" in sig_params and "in_channels" not in cfg:
        cfg["in_channels"] = in_features
    if init_features is not None and "init_features" in sig_params:
        cfg["init_features"] = init_features
    if init_features is not None and "base" in sig_params and "base" not in extra:
        cfg.setdefault("base", init_features)
    cfg = _filter_ctor_kwargs(cls, cfg)
    return cls(**cfg)


def make_backbone_cor_model(exp_name: str, use_cor: bool) -> Type[nn.Module]:
    """
    Generate the Model class of an architecture with redundancy supervision.

    Args:
        exp_name: experiment key, e.g. fcn8s / vmunet
        use_cor: False → base (redundancy is only logged, not added to the loss); True → cs (CS loss added to the loss)
    """
    if exp_name not in BACKBONE_REGISTRY_KEYS:
        raise KeyError(f"Unknown architecture key: {exp_name}")
    registry_key = BACKBONE_REGISTRY_KEYS[exp_name]
    forward_fn = FORWARD_REGISTRY[registry_key]

    # Closure class: each call generates an independent class bound to its own registry_key / forward_fn / use_cor
    class BackboneCORModel(CSFusionMixin, nn.Module):
        EXP_NAME = exp_name
        REGISTRY_KEY = registry_key
        USE_COR = use_cor

        def __init__(
            self,
            in_features=3,
            out_features=1,
            init_features=32,
            dropout_prob=0.1,
            num_patches=16,
            channel_pool=16,
            spatial_min_dist=2,
            cs_fuse_alpha=0.6,
            backbone_extra=None,
            **kwargs,
        ):
            """
            Args:
                in_features / out_features: number of input channels, number of output classes (binary = 1)
                init_features: first-stage channels of CNN-type architectures (overridden by backbone_extra for some architectures)
                dropout_prob: Dropout2d probability after the output of the deepest encoder stage
                num_patches / channel_pool / spatial_min_dist: see FRM
                cs_fuse_alpha: CS fusion coefficient α (used only when use_cor=True)
                backbone_extra: overrides BACKBONE_EXTRA_DEFAULTS (e.g. img_size, variant)
                **kwargs: passed through to the constructor of the original architecture
            """
            super().__init__()
            self.out_features = out_features
            self.use_cor = use_cor
            if use_cor:
                self._init_cs_fuse(cs_fuse_alpha)

            merged_extra = dict(BACKBONE_EXTRA_DEFAULTS.get(registry_key, {}))
            if backbone_extra:
                merged_extra.update(backbone_extra)
            merged_extra.update(kwargs)

            # The original network is the submodule net, whose weight names start with "net."; the redundancy hooks are kept separately in hooks
            self.net = _build_raw_backbone(
                registry_key, in_features, out_features, init_features, merged_extra
            )
            self.hooks = EncoderCORHooks(
                num_patches=num_patches,
                channel_pool=channel_pool,
                spatial_min_dist=spatial_min_dist,
                dropout_prob=dropout_prob,
            )

        def forward(self, x, inference=False):
            """
            inference=True → segmentation probability map;
            training mode: base → (out, c1..c5, s1..s5), cs → (out, scores, c1..c5, s1..s5).
            """
            fuse = self._fuse_cs_scores if self.use_cor else None
            return forward_fn(
                self.net,
                self.hooks,
                x,
                inference,
                self.use_cor,
                fuse,
                self.out_features,
            )

    # Give the generated class a readable name for printing and locating errors, e.g. vmunet_cs_Model
    BackboneCORModel.__name__ = f"{exp_name}_{'cs' if use_cor else 'base'}_Model"
    BackboneCORModel.__qualname__ = BackboneCORModel.__name__
    return BackboneCORModel


def register_all_backbone_cor_models(model_registry: dict) -> None:
    """Register ten architectures × (base, cs), 20 keys in total, into MODEL_REGISTRY."""
    for exp_name in BACKBONE_REGISTRY_KEYS:
        for suffix, use_cor in (("base", False), ("cs", True)):
            key = f"{exp_name}_{suffix}"
            if key in model_registry:
                continue
            model_registry[key] = (make_backbone_cor_model(exp_name, use_cor), use_cor)
