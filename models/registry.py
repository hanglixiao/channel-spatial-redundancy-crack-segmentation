# -*- coding: utf-8 -*-
"""
Unified registry of the models directory: architecture key -> model file and default configuration.

Corresponds to the ten segmentation architectures of Section 4.3.2 of the paper; out_features is
overridden by the training configuration.

Registry mechanism
------------------
MODEL_REGISTRY is a plain dict whose keys are lower-case architecture names (e.g. "fcn8s",
"swinunet") and whose values are::

    {
        "file": model source file name (in this directory; each file provides a Model class as its entry point),
        "default_config": default keyword arguments used to construct that Model,
    }

This file only records "name -> file + default hyperparameters"; it does not store build functions
and is not responsible for instantiation.
The actual construction and the integration of the redundancy constraint are done in cor_core/models:

1. _BACKBONE_MODULES in backbone_cor_model.py maps the same architecture key to a Python module path
   (e.g. "swinunet" -> "models.SwinUNet"), imports it dynamically with importlib and takes its Model class;
2. _build_raw_backbone merges the constructor arguments with the following priority (later ones override earlier ones):
       get_default_config(key) of this file
       -> backbone_cor_model.BACKBONE_EXTRA_DEFAULTS[key]
       -> backbone_extra / remaining kwargs passed by the experiment script
       -> in_features / out_features from the training configuration (and init_features, if the constructor accepts it)
   then filters out unknown arguments according to the signature of Model.__init__ and instantiates the original network;
3. Extraction of the features of each encoder stage does not depend on this registry: FORWARD_REGISTRY in
   backbone_cor_forward.py provides one forward_* function per architecture key, which reproduces the
   original forward pass layer by layer and, at the outputs of the 5 encoder stages
   (shallow to deep), calls EncoderCORHooks.apply to compute the channel redundancy c_k and spatial redundancy s_k
   (BHWC or token features of Transformer / state-space models are first converted to [B, C, H, W]);
   Dropout2d is applied after the deepest stage; the decoder and segmentation head keep their original structure.
4. Each architecture is finally registered in cor_core.models.MODEL_REGISTRY as two models: {key}_base
   (redundancy is only recorded, not added to the loss) and {key}_cs (the CS redundancy constraint enters the loss).
   Note that that registry has the same name as MODEL_REGISTRY in this file but is not the same object,
   and the experiment keys differ slightly from the keys in this file
   (deeplabv3 -> deeplabv3plus, att_unet -> attention_unet).

Every model takes [B, in_features, H, W] as input; the original network outputs [B, out_features, H, W] logits.
"""

import os

# Directory of this file, i.e. the directory containing the model source files
_MODELS_DIR = os.path.dirname(os.path.abspath(__file__))

# Default configuration shared by CNN-type architectures: RGB input, two-class output, 32 channels in the first layer
_COMMON_2C = {"in_features": 3, "out_features": 2, "init_features": 32}

MODEL_REGISTRY = {
    # FCN-8s: 5 FCNBlocks in the encoder, 64 channels in the first layer
    "fcn8s": {
        "file": "FCN_8s.py",
        "default_config": dict(_COMMON_2C, init_features=64),
    },
    # DeepLabv3+: the ResNet-50 backbone has a fixed 3-channel input; init_features is not used
    "deeplabv3plus": {
        "file": "deeplab.py",
        "default_config": {
            "in_features": 3,
            "out_features": 2,
            "pretrained": False,
        },
    },
    # PSPNet: dilated ResNet-50 backbone (output_stride=8) + pyramid pooling
    "pspnet": {
        "file": "PSP_net.py",
        "default_config": {
            "in_features": 3,
            "out_features": 2,
            "backbone": "resnet50",
            "pretrained": False,
            "output_stride": 8,
        },
    },
    # U-Net++ (nested U-Net)
    "unetpp": {
        "file": "U_net_2.py",
        "default_config": dict(_COMMON_2C, init_features=32),
    },
    # SegNet: decoding by max-unpooling with pooling indices
    "segnet": {
        "file": "Segnet.py",
        "default_config": dict(_COMMON_2C, init_features=32),
    },
    # TransUNet: CNN encoder + Transformer bottleneck; img_size / patch_size determine the positional-embedding length
    "transunet": {
        "file": "Transunet.py",
        "default_config": {
            "in_features": 3,
            "out_features": 2,
            "init_features": 64,
            "features": 64,
            "img_size": 256,
            "patch_size": 16,
            "transformer_dim": 512,
            "transformer_layers": 8,
            "transformer_heads": 8,
        },
    },
    # Attention U-Net: attention gates on the skip connections
    "attention_unet": {
        "file": "Attention_Unet.py",
        "default_config": dict(_COMMON_2C, init_features=32),
    },
    # Swin-UNet: Tiny variant; the input must be img_size x img_size
    "swinunet": {
        "file": "SwinUNet.py",
        "default_config": {
            "in_features": 3,
            "out_features": 2,
            "variant": "T",
            "img_size": 256,
            "patch_size": 4,
            "window_size": 8,
        },
    },
    # VM-UNet: Tiny variant, SS2D selective scan; out_features defaults to 1 and is overridden by the configuration during training
    "vmunet": {
        "file": "VMUNet.py",
        "default_config": {
            "in_features": 3,
            "out_features": 1,
            "variant": "T",
            "img_size": 256,
            "patch_size": 4,
            "d_state": 16,
        },
    },
    # Simplified Mask2Former for semantic segmentation: T variant
    "mask2former": {
        "file": "Mask2Former.py",
        "default_config": {
            "in_features": 3,
            "out_features": 2,
            "variant": "T",
        },
    },
}


def list_model_names():
    """Return all registered architecture keys (in alphabetical order)."""
    return sorted(MODEL_REGISTRY.keys())


def resolve_model_file(model_name):
    """
    Return the absolute path of the model source file for an architecture key.

    Args:
        model_name: architecture key; insensitive to case and leading/trailing whitespace

    Returns:
        str, absolute path of the model .py file

    Raises:
        KeyError:          the architecture key is not registered
        FileNotFoundError: the registered file does not exist in this directory
    """
    key = str(model_name).strip().lower()
    if key not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model '{model_name}', available: {', '.join(list_model_names())}"
        )
    filename = MODEL_REGISTRY[key]["file"]
    path = os.path.join(_MODELS_DIR, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file does not exist: {path}")
    return path


def get_default_config(model_name):
    """
    Return the default constructor arguments of an architecture.

    Args:
        model_name: architecture key; insensitive to case and leading/trailing whitespace

    Returns:
        dict, a shallow copy of default_config (modifications by the caller do not affect the registry)

    Raises:
        KeyError: the architecture key is not registered
    """
    key = str(model_name).strip().lower()
    if key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{model_name}'")
    return dict(MODEL_REGISTRY[key]["default_config"])


def build_model_config(model_name, user_config=None):
    """Registry default configuration + user override configuration.

    Args:
        model_name:  architecture key
        user_config: optional overrides (a dict or a mapping convertible to dict); keys with the same name override the defaults

    Returns:
        dict, the merged constructor arguments (only merges configurations; does not instantiate the model)
    """
    config = get_default_config(model_name)
    if user_config:
        config.update(dict(user_config))
    return config
