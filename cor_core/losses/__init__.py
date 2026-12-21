# -*- coding: utf-8 -*-
"""
Segmentation loss factory
================

Available losses (binary: prediction in [0,1], label 0/1; multi-class: Softmax + one-hot, dice recommended):
  dice           — Dice Loss (macro-averaged over classes for multi-class)
  bce            — binary cross-entropy (binary only)
  combined       — weighted sum of BCE + Dice (binary only)
  focal          — Focal Loss (binary only)
  tversky        — Tversky Loss (binary only)
  focal_tversky  — Focal Tversky Loss (binary only)

The main experiments of the paper use dice; Section 4.3.1 uses bce / combined / focal / tversky / focal_tversky
in turn as L_seg, combined with the CS loss for comparison. The inputs of all losses are probability maps that have
already passed through Sigmoid / Softmax; no activation is applied again inside the loss. All losses are computed over
all pixels of the whole batch (not averaged per image).
"""
from __future__ import annotations

from .BCELoss import BCELoss
from .CombinedLoss import CombinedLoss
from .DiceLoss import DiceLoss
from .FocalLoss import FocalLoss
from .Focal_tversky_loss import Focal_tversky_loss
from .Tversky_loss import Tversky_loss

# Config item LOSS_NAME → loss class; every class is constructed without arguments using default hyperparameters
LOSS_REGISTRY = {
    "dice": DiceLoss,
    "bce": BCELoss,
    "combined": CombinedLoss,
    "focal": FocalLoss,
    "tversky": Tversky_loss,
    "focal_tversky": Focal_tversky_loss,
}


def build_loss(name: str):
    """
    Instantiate a loss function by name (insensitive to case and leading/trailing spaces).

    Returns:
        nn.Module, called as loss_fn(pred, target), returning a 0-dim tensor.
    """
    key = name.lower().strip()
    if key not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss: {name}, available: {list(LOSS_REGISTRY)}")
    return LOSS_REGISTRY[key]()
