# -*- coding: utf-8 -*-
"""
Unified experimental protocol for Chapter 4 of the paper
========================================================

Consistent with Chapters 2-3 of the main text: all channels take part in the redundancy
computation, the spatial branch uses a 4×4 grid (NUM_PATCHES=16) and excludes the 8-neighbourhood
(SPATIAL_MIN_DIST=2), the channel branch is pooled to 16×16,
average pooling + Pearson |r|, L_CS = α·L_C + (1−α)·L_S, redundancy weight w=0.1,
Adam lr=1e-3, batch 8, 200 epochs, seed=42.

For CS, α is trained one value at a time over ALPHA_LIST, and the α with the highest validation-set
IoU (best_val_iou in summary.txt) is selected; the paper reports the test-set metrics of that run.
cs_alpha_jobs / select_best_alpha generate the α sweep jobs and read the results back for selection,
respectively.

This module only defines constants and utility functions and is not run directly. Typical usage in
each sec4_*.py:
  1. base_cfg(OUTPUT_ROOT) builds the shared configuration (i.e. the override values for the
     configuration section of run_train);
  2. non-CS jobs are written directly as job dicts, CS jobs are expanded by cs_alpha_jobs into one
     training run per α;
  3. cor_core.exp_runner.run_grid trains them one after another, and make_report summarizes all runs;
  4. select_best_alpha reads back the best_val_iou of each α for selection, write_alpha_selection writes
     alpha_selection.csv, and the run with the selected α is then used to build the Base vs CS comparison table.

Experiment directory naming (consistent with run_train / exp_runner.exp_dirname):
  <dataset>_<model>_<loss>_w<COR_WEIGHT><suffix>
  Example: CUMT_Crack_base_dice_w0.1, CUMT_Crack_cs_dice_w0.1_a0p6 (α=0.6)
"""
from __future__ import annotations

import csv
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

# opensource root directory (parent of experiments/); added to sys.path so that cor_core and run_train can be imported
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from cor_core.ablation_report import _parse_summary
from cor_core.exp_runner import exp_dirname, resolve_output_root

# The constants below are written by base_cfg() into the variables of the same name in the
# configuration section of run_train; see run_train.py for their meaning.

# ---------- Data ----------
# Data root directory (relative to the opensource root directory), containing <dataset>/{train,val,test}/{images,labels}
DATA_ROOT = "data"

# ---------- CS redundancy constraint ----------
# Total number of grid cells of the spatial branch: 16 -> 4×4 grid (overridden to 64 / 256 by the script in 4.1.1)
NUM_PATCHES = 16
# Adaptive average pooling side length of the channel branch: 16 -> 16×16
CHANNEL_POOL = 16
# Minimum Chebyshev distance of grid-cell pairs in the spatial branch: 2 = exclude the 8-neighbourhood (78 pairs kept for 4×4)
SPATIAL_MIN_DIST = 2
# α search list shared by all experiments (including the 4.1.2 ablation); 0.1/0.2/0.8/0.9 are not swept:
# in those cases the weight of the other branch is only 0.1-0.2, so the joint constraint approximately
# degenerates into a single-dimension (channel-only or spatial-only) constraint,
# and single-dimension constraints are already examined separately by Base + C / Base + S; restricting
# α to 0.3-0.7 keeps the constraint weight of both dimensions no lower than 0.3, while controlling the
# training cost.
ALPHA_LIST = [0.3, 0.4, 0.5, 0.6, 0.7]
# Redundancy / auxiliary loss weight w: total loss (1−w)·L_seg + w·L_CS
COR_WEIGHT = 0.1

# ---------- Model / training ----------
# Number of input channels (RGB)
IN_FEATURES = 3
# Number of output channels for binary segmentation; the multi-class experiments (4.3.4) override it per dataset in the job
OUT_FEATURES_BINARY = 1
# Number of channels of the first U-Net stage (overridden separately for each architecture in 4.3.2)
INIT_FEATURES = 32
# Dropout2d probability after the deepest encoder output
DROPOUT_PROB = 0.1
# Training batch size
BATCH_SIZE = 8
# Total number of training epochs
NUM_EPOCHS = 200
# Select the best weights by validation-set IoU within the last PATIENCE epochs; equal to NUM_EPOCHS means selection over the whole run
PATIENCE = 200
# Adam learning rate
LR = 1e-3
# Number of DataLoader worker processes (0 = load in the main process).
# Override on the server without editing this file, e.g. COR_NUM_WORKERS=8.
NUM_WORKERS = int(os.environ.get("COR_NUM_WORKERS", "0"))
# Random seed
RANDOM_SEED = 42
# Use the GPU when CUDA is available
USE_CUDA = True
# After training, predict the test set with the best weights
RUN_PREDICT = True
# After prediction, compute test-set Precision / Recall / F1 / IoU
RUN_EVAL = True


def project_root() -> str:
    """Return the absolute path of the opensource root directory."""
    return _ROOT


def alpha_tag(alpha: float) -> str:
    """0.6 -> a0p6

    Convert α into a short tag usable in directory names: keep at most 4 decimal places, strip
    trailing zeros, and replace the decimal point with p.

    Args:
        alpha: CS fusion coefficient α.

    Returns:
        A string such as "a0p3" or "a0p6".
    """
    # First format to 4 decimal places, then strip redundant zeros and a trailing decimal point
    s = f"{float(alpha):.4f}".rstrip("0").rstrip(".")
    return "a" + s.replace(".", "p")


def cs_exp_suffix(alpha: float) -> str:
    """Directory suffix of a CS experiment, marking only α, e.g. _a0p6.

    Args:
        alpha: CS fusion coefficient α.

    Returns:
        A suffix starting with an underscore, used as EXP_SUFFIX of run_train,
        so that runs of the same CS configuration with different α land in different directories.
    """
    return f"_{alpha_tag(alpha)}"


def num_patches_grid_label(n: int) -> str:
    """Convert the total number of spatial grid cells into an x-axis label for the report, e.g. 16 -> "16(4x4)".

    The side length is computed in the same way as in the FRM: max(2, ⌊√n⌋).

    Args:
        n: NUM_PATCHES.

    Returns:
        A string of the form "<n>(<side>x<side>)".
    """
    side = max(2, int(math.isqrt(n)))
    return f"{n}({side}x{side})"


def base_cfg(output_root: str, **overrides: Any) -> Dict[str, Any]:
    """Build the shared configuration dict used by run_grid.

    The key names are the same as the variables of the configuration section of run_train; run_grid
    writes them into run_train before training.
    DATASET_NAME / MODEL_NAME / LOSS_NAME are not set here; they are specified by the
    dataset / model / loss fields of each job.

    Args:
        output_root: output root directory of this section's experiments (relative to the opensource root directory), e.g. "output_sec4_1_2_ablation".
        **overrides: configuration items to be replaced as a whole, e.g. BATCH_SIZE=4.

    Returns:
        Configuration dict merging the unified protocol constants with overrides.
    """
    cfg: Dict[str, Any] = {
        "DATA_ROOT": DATA_ROOT,
        "COR_WEIGHT": COR_WEIGHT,
        "IN_FEATURES": IN_FEATURES,
        "OUT_FEATURES": OUT_FEATURES_BINARY,
        "COLOR_MAP_FILE": None,
        "INIT_FEATURES": INIT_FEATURES,
        "BACKBONE_EXTRA": {},
        "ENH_EXTRA": {},
        "DROPOUT_PROB": DROPOUT_PROB,
        "NUM_PATCHES": NUM_PATCHES,
        "CHANNEL_POOL": CHANNEL_POOL,
        "SPATIAL_MIN_DIST": SPATIAL_MIN_DIST,
        # Non-CS jobs do not use α; CS jobs override it one by one via cs_alpha_jobs
        # The middle value of ALPHA_LIST (0.5) is used as a placeholder
        "COR_CS_FUSE_ALPHA": ALPHA_LIST[len(ALPHA_LIST) // 2],
        "BATCH_SIZE": BATCH_SIZE,
        "NUM_EPOCHS": NUM_EPOCHS,
        "PATIENCE": PATIENCE,
        "LR": LR,
        "NUM_WORKERS": NUM_WORKERS,
        "RANDOM_SEED": RANDOM_SEED,
        "USE_CUDA": USE_CUDA,
        "OUTPUT_ROOT": output_root,
        # The directory suffix is empty by default; the CS α sweep, the 4.1.1 grid sweep, etc. set it separately in the job
        "EXP_SUFFIX": "",
        "RUN_PREDICT": RUN_PREDICT,
        "RUN_EVAL": RUN_EVAL,
    }
    cfg.update(overrides)
    return cfg


def cs_alpha_jobs(
    label: str,
    dataset: str,
    model: str,
    loss: str,
    alphas: Sequence[float] = ALPHA_LIST,
    **extra: Any,
) -> List[Dict[str, Any]]:
    """Generate the α sweep jobs for one CS configuration (one independent training run per α).

    Args:
        label: label prefix of this CS configuration in the report; the generated label is "<label>|α=<a>".
        dataset: dataset name (directory name under data/).
        model: CS-type model name, e.g. "cs" or "fcn8s_cs".
        loss: main segmentation loss name, e.g. "dice".
        alphas: list of α values to sweep; defaults to ALPHA_LIST (5 values).
        **extra: fields appended to each job, e.g. COR_WEIGHT=0.02, overrides={...},
            out_features / COLOR_MAP_FILE, etc., passed to run_grid unchanged.

    Returns:
        List of job dicts with length len(alphas); the EXP_SUFFIX of each job is _a<α>,
        corresponding to a directory such as CUMT_Crack_cs_dice_w0.1_a0p3.
    """
    jobs = []
    for a in alphas:
        job = {
            "label": f"{label}|α={a}",
            "dataset": dataset,
            "model": model,
            "loss": loss,
            "COR_CS_FUSE_ALPHA": float(a),
            "EXP_SUFFIX": cs_exp_suffix(a),
        }
        job.update(extra)
        jobs.append(job)
    return jobs


def read_best_val_iou(exp_dir: str) -> Optional[float]:
    """Read the best validation-set IoU of one run.

    Args:
        exp_dir: experiment directory (containing summary.txt).

    Returns:
        The float value of best_val_iou in summary.txt; None if the file or field is missing or cannot be converted.
    """
    v = _parse_summary(os.path.join(exp_dir, "summary.txt")).get("best_val_iou")
    try:
        return None if v is None else float(v)
    except ValueError:
        return None


def select_best_alpha(
    output_root: str,
    dataset: str,
    model: str,
    loss: str,
    cor_weight: float = COR_WEIGHT,
    alphas: Sequence[float] = ALPHA_LIST,
) -> Optional[Dict[str, Any]]:
    """
    Select the α with the highest validation-set IoU among the completed α sweep results.
    Returns {"alpha", "best_val_iou", "exp_dir", "exp_name"}; returns None if all are missing.

    The selection is based only on validation-set metrics, never on the test set; when validation-set
    IoUs are equal, the α that comes earlier in alphas is kept.

    Args:
        output_root: output root directory of this section's experiments (relative to the opensource root directory, or absolute).
        dataset / model / loss: same as when the jobs were generated by cs_alpha_jobs; used to build the directory names.
        cor_weight: redundancy weight w, part of the directory name; defaults to COR_WEIGHT.
        alphas: list of candidate α values; defaults to ALPHA_LIST.

    Returns:
        Info dict of the best run, or None (no summary.txt readable for any α).
    """
    out_root = resolve_output_root(output_root)
    best = None
    for a in alphas:
        # Build the experiment directory of this α with the same rule as in training; α values with missing results are skipped
        name = exp_dirname(dataset, model, loss, cor_weight, cs_exp_suffix(a))
        exp_dir = os.path.join(out_root, name)
        iou = read_best_val_iou(exp_dir)
        if iou is None:
            continue
        if best is None or iou > best["best_val_iou"]:
            best = {"alpha": float(a), "best_val_iou": iou, "exp_dir": exp_dir, "exp_name": name}
    return best


def write_alpha_selection(rows: List[Dict[str, Any]], path: str) -> None:
    """Write the α selection table (each item of rows contains group / alpha / best_val_iou / exp_name).

    The CSV is saved with utf-8-sig encoding so that Excel can open it directly; the selection results
    are also printed to the terminal line by line.

    Args:
        rows: usually the return value of select_best_alpha with an added group field (e.g. dataset name, loss name);
            missing fields are written as empty.
        path: output CSV path, usually <report directory>/alpha_selection.csv.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = ["group", "alpha", "best_val_iou", "exp_name"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    for r in rows:
        print(f"  [α selection] {r.get('group')}: α={r.get('alpha')}  val IoU={r.get('best_val_iou')}")
    print(f"α selection table: {path}")
