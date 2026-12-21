# -*- coding: utf-8 -*-
"""
Segmentation metrics
====================

Responsibilities of this module:
  Compute pixel-level Precision / Recall / F1 / IoU, i.e. the evaluation metrics used in the
  experimental part of the paper.

Main public functions:
  - binary_metrics       : P / R / F1 / IoU for binary masks
  - multiclass_metrics   : macro-averaged P / R / F1 / IoU for multi-class index maps
  - segmentation_metrics : automatically chooses binary / multi-class from the number of channels
                           of the probability map (used during training and validation)
  - per_class_iou        : per-class IoU for the multi-class case

Call graph:
  - train/train_base.py and train/train_cor.py call segmentation_metrics for every batch;
  - evaluate.py calls binary_metrics / multiclass_metrics / per_class_iou for every test image.

Formulas (TP / FP / FN are pixel counts; eps = 1e-7 is used for smoothing to avoid division by zero):
  Precision = (TP + eps) / (TP + FP + eps)
  Recall    = (TP + eps) / (TP + FN + eps)
  F1        = 2·P·R / (P + R + eps)        (ignoring eps, equivalent to Dice = 2TP / (2TP + FP + FN))
  IoU       = (TP + eps) / (TP + FP + FN + eps)

Aggregation convention (the code is authoritative):
  - The functions in this module accumulate TP / FP / FN over "the whole array passed in" and then
    compute the metrics once, i.e. pixels are accumulated globally over the input array, with no
    per-image averaging inside the function.
  - The caller therefore determines how averaging is done:
      * Training: the pixels of the 8 images in each batch (batch_size=8) are pooled and computed once,
        then averaged over all batches;
      * Validation: val_loader has batch_size=1, which amounts to computing per image and averaging
        over the validation set (best_val_iou is this value);
      * Test: evaluate.py computes per image and averages over the test set (test_iou etc. are this value).
  - Effect of the smoothing term: if an image has no foreground in either prediction or ground truth
    (TP=FP=FN=0), P = R = IoU = 1 and F1 ≈ 1.

Binary: pixel-level P/R/F1/IoU after thresholding at 0.5.
Multi-class: after argmax, macro-average over the foreground classes (1..C-1); if no foreground class
is present, fall back to the macro-average including background.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _prf1_iou_from_counts(tp: float, fp: float, fn: float, eps: float = 1e-7):
    """
    Compute P / R / F1 / IoU from pixel counts.

    Args:
        tp (float): number of true-positive pixels (predicted positive and ground truth positive).
        fp (float): number of false-positive pixels (predicted positive but ground truth negative).
        fn (float): number of false-negative pixels (predicted negative but ground truth positive).
        eps (float): smoothing term, default 1e-7; eps is added to both numerator and denominator,
            so all metrics tend to 1 for an empty image.

    Returns:
        tuple[float, float, float, float]: (precision, recall, f1, iou), all in [0, 1].
            precision = (tp + eps) / (tp + fp + eps)
            recall    = (tp + eps) / (tp + fn + eps)
            f1        = 2·p·r / (p + r + eps)
            iou       = (tp + eps) / (tp + fp + fn + eps)
    """
    p = (tp + eps) / (tp + fp + eps)
    r = (tp + eps) / (tp + fn + eps)
    f1 = 2 * p * r / (p + r + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    return p, r, f1, iou


def binary_metrics(pred: np.ndarray, true: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Binary segmentation metrics (positive class = crack / foreground).

    Args:
        pred (np.ndarray): predicted mask, bool or 0/1, any shape (e.g. [B,1,H,W] or [H,W]).
        true (np.ndarray): ground-truth mask, bool or 0/1, same shape as pred or broadcastable.

    Returns:
        tuple[float, float, float, float]: (precision, recall, f1, iou).
        TP / FP / FN are accumulated over all pixels of pred / true (including the batch dimension)
        and the metrics are computed once; see _prf1_iou_from_counts for the formulas.
    """
    pred_b = pred.astype(bool)
    true_b = true.astype(bool)
    tp = float(np.sum(pred_b & true_b))
    fp = float(np.sum(pred_b & (~true_b)))
    fn = float(np.sum((~pred_b) & true_b))
    return _prf1_iou_from_counts(tp, fp, fn)


def multiclass_metrics(
    pred_idx: np.ndarray,
    true_idx: np.ndarray,
    num_classes: int,
    ignore_background: bool = True,
) -> Tuple[float, float, float, float]:
    """
    Macro-averaged P/R/F1/IoU over a given set of classes.

    For each class c, binarize as "c vs. not c" and call binary_metrics to obtain the metrics of
    that class, then take the arithmetic mean over the participating classes (macro average):
        mIoU = (1 / |K|) · Σ_{c∈K} IoU_c, and likewise for P / R / F1.
    K contains only classes that appear at least once in pred or true; classes that appear in
    neither are skipped and not included in the average.

    Args:
        pred_idx (np.ndarray): predicted class-index map, int, shape [H,W] or [B,H,W], values 0..C-1.
        true_idx (np.ndarray): ground-truth class-index map, same shape as pred_idx.
        num_classes (int): total number of classes C (including background, background id=0).
        ignore_background (bool): default True, average only over the foreground classes 1..C-1;
            if none of these classes exist in pred or true, recompute including background 0..C-1.
            If False, average directly over 0..C-1.

    Returns:
        tuple[float, float, float, float]: macro-averaged (precision, recall, f1, iou);
        if no class participates, returns (1.0, 1.0, 1.0, 1.0).
    """
    classes = list(range(1, num_classes)) if ignore_background else list(range(num_classes))
    if not classes:
        classes = list(range(num_classes))

    ps, rs, f1s, ious = [], [], [], []
    for c in classes:
        # One-vs-rest binarization: [H,W] or [B,H,W] bool
        pred_c = pred_idx == c
        true_c = true_idx == c
        # This class exists in neither prediction nor ground truth: skip it, not counted in the macro average
        if not np.any(pred_c) and not np.any(true_c):
            continue
        p, r, f1, iou = binary_metrics(pred_c, true_c)
        ps.append(p)
        rs.append(r)
        f1s.append(f1)
        ious.append(iou)

    # All foreground classes are absent: fall back to the macro average including background
    if not ious and ignore_background:
        return multiclass_metrics(pred_idx, true_idx, num_classes, ignore_background=False)
    if not ious:
        return 1.0, 1.0, 1.0, 1.0
    return float(np.mean(ps)), float(np.mean(rs)), float(np.mean(f1s)), float(np.mean(ious))


def segmentation_metrics(
    pred_prob: np.ndarray,
    true_label: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Automatically choose binary / multi-class metrics from the number of channels
    (used in the training and validation loops).

    - C <= 1 (binary): binarize with pred_prob > 0.5 and true_label > 0.5, then call binary_metrics,
      accumulating pixels globally over the whole batch;
    - C > 1 (multi-class): argmax over the channel dimension to get index maps, then call
      multiclass_metrics (ignore_background=True, macro average over foreground classes),
      likewise accumulating per-class counts over the whole batch.

    Args:
        pred_prob (np.ndarray): model output probabilities, [B,C,H,W] or [C,H,W], values in [0, 1]
            (Sigmoid output for binary, channel-wise Softmax output for multi-class).
        true_label (np.ndarray): one-hot of the same shape, or binary [B,1,H,W] (0/1).

    Returns:
        tuple[float, float, float, float]: (precision, recall, f1, iou).

    Raises:
        ValueError: the input has neither 3 nor 4 dimensions.
    """
    pred = np.asarray(pred_prob)
    true = np.asarray(true_label)
    # [C,H,W] → [1,C,H,W], unify to 4D
    if pred.ndim == 3:
        pred = pred[None, ...]
        true = true[None, ...]
    if pred.ndim != 4:
        raise ValueError(f"Expected 4D [B,C,H,W], got {pred.shape}")

    c = pred.shape[1]
    if c <= 1:
        # Binary: threshold 0.5, [B,1,H,W] bool
        return binary_metrics(pred > 0.5, true > 0.5)

    # Multi-class: [B,C,H,W] → [B,H,W], values 0..C-1
    pred_idx = np.argmax(pred, axis=1)
    true_idx = np.argmax(true, axis=1)
    return multiclass_metrics(pred_idx, true_idx, c, ignore_background=True)


def per_class_iou(
    pred_idx: np.ndarray,
    true_idx: np.ndarray,
    num_classes: int,
) -> Dict[int, float]:
    """
    Return the IoU of every class (including background class 0).

    Args:
        pred_idx (np.ndarray): predicted class-index map, int, [H,W] or [B,H,W].
        true_idx (np.ndarray): ground-truth class-index map, same shape as pred_idx.
        num_classes (int): total number of classes C (including background).

    Returns:
        dict[int, float]: {class_id: IoU_c}, IoU_c = TP_c / (TP_c + FP_c + FN_c) (with eps smoothing);
        if a class exists in neither pred nor true its value is NaN, which the caller (evaluate.py)
        skips when averaging.
    """
    out = {}
    for c in range(num_classes):
        pred_c = pred_idx == c
        true_c = true_idx == c
        if not np.any(pred_c) and not np.any(true_c):
            out[c] = float("nan")
            continue
        _, _, _, iou = binary_metrics(pred_c, true_c)
        out[c] = iou
    return out
