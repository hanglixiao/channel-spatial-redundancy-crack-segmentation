# -*- coding: utf-8 -*-
"""
Test-set evaluation
===================

Responsibilities of this module:
  Compare the prediction-mask directory with the ground-truth label directory pair by pair
  ("zip after sorting"), and compute Precision / Recall / F1 / IoU for each image and their
  overall average, i.e. the test-set metrics reported in the paper.

Main public functions:
  - evaluate_predictions : computes per-image metrics, prints / writes the details to a file,
                           and returns the test-set averages

Call graph:
  - run_train.main() calls it after predict.predict has written <exp>/predictions/;
    output_file points to <exp>/evaluation_metrics.txt; the return value is written to
    test_precision / test_recall / test_f1 / test_iou in summary.txt.
  - ablation_report._parse_eval_file parses the "Average:" block from evaluation_metrics.txt,
    so the print format of this file is a contract with the downstream parser; keep both in sync when modifying it.
  - Per-image metrics are computed by metrics.binary_metrics / multiclass_metrics / per_class_iou.

Label reading:
  - Binary: grayscale >128 is the positive class
  - Color multi-class: a ColorMap is required; foreground-class metrics are macro-averaged and per-class IoU is printed
  - Index multi-class: num_classes>1 and no ColorMap; the grayscale pixel is the class_id

Aggregation convention:
  P / R / F1 / IoU are first computed for each image separately (pixels accumulated within the image),
  then the arithmetic mean is taken over all test images:
      avg_IoU = (1 / N) · Σ_i IoU_i, and likewise for the other metrics (N is the number of successfully paired images).
  TP / FP / FN are NOT accumulated globally over the whole test set.

Pairing caveats:
  The two directories are each sorted by file name and then matched one-to-one (zip), not by stem;
  if the two directories contain different numbers of files, the shorter one determines the truncation.
  predict outputs <stem>.png, so the files in test/labels must correspond one-to-one with test/images
  in the same sort order, and the directories should contain no other files.
"""
from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np

from cor_core.colormap import ColorMap, color_label_to_index
from cor_core.cv_io import imread
from cor_core.metrics import binary_metrics, multiclass_metrics, per_class_iou


def _load_pred_true_index(
    pred_path: str,
    true_path: str,
    color_map: Optional[ColorMap],
    num_classes: int,
):
    """
    Read one pair of prediction and ground-truth images and convert both into class-index maps.

    Args:
        pred_path (str): path of the prediction image (PNG output by predict).
        true_path (str): path of the ground-truth annotation.
        color_map (ColorMap | None): if not None, read as color multi-class (BGR → class_id).
        num_classes (int): number of classes (including background); if >1 and no color_map, read as an index map.

    Returns:
        tuple[np.ndarray, np.ndarray]: (pred_idx, true_idx), both int64 with shape [H, W].
            Color / index multi-class: values 0..C-1; binary: values 0/1 (grayscale >128 → 1).

    Raises:
        RuntimeError: failed to read either image.
    """
    # Color multi-class: convert to indices via the color map, [H,W,3] BGR → [H,W] int64
    if color_map is not None:
        pred = imread(pred_path, cv2.IMREAD_COLOR)
        true = imread(true_path, cv2.IMREAD_COLOR)
        if pred is None or true is None:
            raise RuntimeError(f"Failed to read image: {pred_path} / {true_path}")
        return color_label_to_index(pred, color_map), color_label_to_index(true, color_map)

    # Index multi-class: pixel value is the class_id; if multi-channel, take channel 0
    if num_classes > 1:
        pred = imread(pred_path, cv2.IMREAD_UNCHANGED)
        true = imread(true_path, cv2.IMREAD_UNCHANGED)
        if pred is None or true is None:
            raise RuntimeError(f"Failed to read image: {pred_path} / {true_path}")
        if pred.ndim == 3:
            pred = pred[:, :, 0]
        if true.ndim == 3:
            true = true[:, :, 0]
        return pred.astype(np.int64), true.astype(np.int64)

    # Binary: grayscale threshold 128, <=128 → 0 (background), >128 → 1 (crack)
    pred = imread(pred_path, cv2.IMREAD_GRAYSCALE)
    true = imread(true_path, cv2.IMREAD_GRAYSCALE)
    if pred is None or true is None:
        raise RuntimeError(f"Failed to read image: {pred_path} / {true_path}")
    true = true.copy()
    pred = pred.copy()
    true[true <= 128] = 0
    true[true > 128] = 1
    pred[pred <= 128] = 0
    pred[pred > 128] = 1
    return pred.astype(np.int64), true.astype(np.int64)


def evaluate_predictions(
    prediction_dir,
    true_dir,
    output_file=None,
    color_map: Optional[ColorMap] = None,
    num_classes: int = 1,
):
    """
    Evaluate predictions image by image and return the test-set average metrics.

    Args:
        prediction_dir (str): directory of prediction results (e.g. <exp>/predictions/).
        true_dir (str): directory of ground-truth annotations (e.g. data/<DATASET>/test/labels/).
        output_file (file | None): default None. If an opened text file handle is given, the per-image
            details and the averages are written to that file; if None, the details are printed to the console.
        color_map (ColorMap | None): default None. Multi-class color map; if provided, evaluate as color multi-class.
        num_classes (int): default 1 (binary). Number of classes (including background); overridden by the color map if present.

    Returns:
        dict: arithmetic mean of the per-image metrics over the test set
            - avg_precision / avg_iou / avg_recall / avg_f1 (float): 0.0 if there are no images;
            - for multi-class, additionally per_class_iou (dict[int, float]): the IoU of each class averaged
              over "the images in which that class appears" (an image where the class exists in neither
              prediction nor ground truth is not counted); NaN if the class never appears.

    Output format (written to output_file, parsed by ablation_report):
        Image: <file name>
           Precision: x.xxxx    Recall: x.xxxx    F1 Score: x.xxxx    IOU: x.xxxx
           per-class IoU: ...          (multi-class only)
        ...
        Average:
           Precision: ...   Recall: ...   F1 Score: ...   IOU: ...
        Per-class mean IoU: ...        (multi-class only)
    At the end the function prints the averages to the console once more (regardless of whether output_file is given).
    """
    if color_map is not None:
        num_classes = color_map.num_classes

    # Lists of per-image metrics, averaged at the end
    precision_list = []
    iou_list = []
    recall_list = []
    f1_list = []
    # Per-class IoU: class_id → list of IoUs over the images in which that class appears
    class_iou_lists = {c: [] for c in range(num_classes)}

    # Match one-to-one after sorting by file name (not by stem)
    prediction_files = sorted(os.listdir(prediction_dir))
    true_files = sorted(os.listdir(true_dir))

    # Output target: console by default; written to the file if output_file is given
    print_func = print if output_file is None else (
        lambda *args, **kwargs: print(*args, file=output_file, **kwargs)
    )

    multiclass = num_classes > 1 or color_map is not None

    for pred_file, true_file in zip(prediction_files, true_files):
        # pred_idx / true_idx: [H, W] int64
        pred_idx, true_idx = _load_pred_true_index(
            os.path.join(prediction_dir, pred_file),
            os.path.join(true_dir, true_file),
            color_map,
            num_classes,
        )

        if multiclass:
            # Per-image macro average over foreground classes
            precision, recall, f1, iou = multiclass_metrics(
                pred_idx, true_idx, num_classes, ignore_background=True
            )
            cio = per_class_iou(pred_idx, true_idx, num_classes)
            for c, v in cio.items():
                if not np.isnan(v):
                    class_iou_lists[c].append(v)
        else:
            # Per-image binary metrics (0/1 int64 converted to bool internally)
            precision, recall, f1, iou = binary_metrics(pred_idx, true_idx)

        precision_list.append(precision)
        iou_list.append(iou)
        recall_list.append(recall)
        f1_list.append(f1)

        print_func(f"Image: {pred_file}")
        print_func(
            f"   Precision: {precision:.4f}",
            f"   Recall: {recall:.4f}",
            f"   F1 Score: {f1:.4f}",
            f"   IOU: {iou:.4f}",
        )
        if multiclass:
            parts = []
            for c in range(num_classes):
                name = (
                    color_map.id_to_name.get(c, str(c))
                    if color_map is not None
                    else str(c)
                )
                v = cio.get(c, float("nan"))
                parts.append(f"{name}:{v:.4f}" if not np.isnan(v) else f"{name}:n/a")
            print_func("   per-class IoU: " + "  ".join(parts))

    # Test-set average: arithmetic mean of the per-image metrics
    avg_precision = float(np.mean(precision_list)) if precision_list else 0.0
    avg_iou = float(np.mean(iou_list)) if iou_list else 0.0
    avg_recall = float(np.mean(recall_list)) if recall_list else 0.0
    avg_f1 = float(np.mean(f1_list)) if f1_list else 0.0

    # The "Average:" block is the parsing anchor of ablation_report._parse_eval_file
    print_func("\nAverage:")
    print_func(
        f"   Precision: {avg_precision:.4f}",
        f"   Recall: {avg_recall:.4f}",
        f"   F1 Score: {avg_f1:.4f}",
        f"   IOU: {avg_iou:.4f}",
    )

    result = {
        "avg_precision": avg_precision,
        "avg_iou": avg_iou,
        "avg_recall": avg_recall,
        "avg_f1": avg_f1,
    }

    if multiclass:
        # Per-class IoU averaged over the images in which that class appears
        per_cls = {}
        print_func("\nPer-class mean IoU:")
        for c in range(num_classes):
            name = (
                color_map.id_to_name.get(c, str(c))
                if color_map is not None
                else str(c)
            )
            vals = class_iou_lists[c]
            mean_v = float(np.mean(vals)) if vals else float("nan")
            per_cls[c] = mean_v
            print_func(
                f"   [{c}] {name}: {mean_v:.4f}" if not np.isnan(mean_v) else f"   [{c}] {name}: n/a"
            )
        result["per_class_iou"] = per_cls

    # Always print the averages to the console once more (they appear twice when output_file is None)
    print("\nAverage:")
    print(
        f"   Precision: {avg_precision:.4f}",
        f"   Recall: {avg_recall:.4f}",
        f"   F1 Score: {avg_f1:.4f}",
        f"   IOU: {avg_iou:.4f}",
    )

    return result
