# -*- coding: utf-8 -*-
"""
Single-run training entry point (called by experiments/sec4_*.py)
=================================================================

One run does the following: build data / model / loss -> train (save the best weights by
validation-set IoU) -> predict the test set with the best weights -> compute
Precision / Recall / F1 / IoU.

The per-section scripts under experiments/ override the module-level variables of the
configuration section below through cor_core.exp_runner and then call main(); you can also
edit the configuration section directly and run this file for a single debugging run:

  python run_train.py

This file has no command-line arguments; all settings are made by editing the module-level
variables of the "configuration section". When called by a batch script,
exp_runner.apply_base_settings() overrides these variables with setattr; the overridable keys
are listed in _RT_KEYS in cor_core/exp_runner.py.

The defaults of the configuration section are the unified protocol of the paper
"A channel–spatial redundancy constraint method for deep learning crack segmentation"
(Sections 2-3):
  all channels take part in the redundancy computation; spatial branch with a 4×4 grid
  (NUM_PATCHES=16), excluding the 8-neighbourhood (SPATIAL_MIN_DIST=2); channel branch pooled
  to 16×16 (CHANNEL_POOL=16);
  average pooling + Pearson |r|; L_CS = α·L_C + (1−α)·L_S; total loss (1−w)·L_seg + w·L_CS, w=0.1;
  Adam lr=1e-3, 200 epochs, seed=42.

  Here L_C = mean(c1..c5) and L_S = mean(s1..s5), where c_i / s_i are the channel redundancy /
  spatial redundancy computed by the FRM on the features of the i-th encoder stage
  (4 encoder stages + bottleneck):
    - channel redundancy c: the features are adaptively average-pooled to
      CHANNEL_POOL×CHANNEL_POOL, then the mean of the absolute pairwise Pearson correlation
      coefficients |r| over all channels is taken;
    - spatial redundancy s: the features are divided into a √NUM_PATCHES×√NUM_PATCHES grid, and
      the mean Pearson |r| is computed only over grid-cell pairs with Chebyshev distance
      ≥ SPATIAL_MIN_DIST (78 pairs for a 4×4 grid with distance ≥2).
  In the paper, α is trained one value at a time over {0.3, 0.4, 0.5, 0.6, 0.7} and selected by
  validation-set IoU; this sweep is done by cs_alpha_jobs / select_best_alpha in
  experiments/_protocol.py, and this file uses only one α per run (COR_CS_FUSE_ALPHA).

Models (MODEL_NAME):
  base / c / s / cs                  — Baseline / +C / +S / +CS on U-Net (4.1)
  {arch}_base / {arch}_cs            — ten segmentation architectures (4.3.2)
  enh_* / aux_*                      — module enhancement / auxiliary supervision methods (4.4)

  Whether a model adds an auxiliary term to the loss is determined by use_cor_loss in the
  registry MODEL_REGISTRY:
    use_cor_loss=True  (c / s / cs / {arch}_cs / aux_*) -> train_cor,
                         total loss (1−w)·L_seg + w·auxiliary term;
    use_cor_loss=False (base / {arch}_base / enh_*)     -> train_base, L_seg only.

Output (one directory per run):
  <OUTPUT_ROOT>/<DATASET>_<MODEL>_<LOSS>_w<COR_WEIGHT><EXP_SUFFIX>/
    best_model.pt            weights with the best validation-set IoU
    summary.txt              configuration + best validation metrics (best_val_iou etc.) + test-set metrics
    train_history.json       per-epoch training / validation curve data
    evaluation_metrics.txt   per-image and average Precision / Recall / F1 / IoU on the test set
    predictions/             predicted masks for the test set
    model/                   snapshot of the model source code used in this run
  Example: output/CUMT_Crack_cs_dice_w0.1/
"""
from __future__ import annotations

import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

# opensource root directory; added to sys.path so that cor_core can be imported from any working directory
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from cor_core.colormap import resolve_color_map
from cor_core.dataset import SegmentationDataset
from cor_core.evaluate import evaluate_predictions
from cor_core.experiment import ExperimentRun
from cor_core.losses import build_loss
from cor_core.models import build_model
from cor_core.predict import predict
from cor_core.train import train_base, train_cor

# =============================================================================
#                          CONFIGURATION SECTION
# =============================================================================

# Every variable in this section can be overridden by the batch scripts in experiments/
# (via exp_runner.apply_base_settings).
# "Paper default" in the comments below refers to the value in the current code, which matches
# the unified protocol in experiments/_protocol.py.

# ---------- Data / model / loss ----------
# Dataset name, corresponding to the directory data/<DATASET_NAME>/{train,val,test}/{images,labels}.
# Values: CUMT_Crack (main experiments); big_crack / CFD118 / crack410 / DeepCrack / Tunnel200 (4.3.3);
#       CUMT2533 / S2DS (4.3.4 multi-class, COLOR_MAP_FILE must also be set). Paper default "CUMT_Crack".
DATASET_NAME = "CUMT_Crack"         # data/<DATASET_NAME>/{train,val,test}/{images,labels}
# Data root directory; a relative path is resolved against the directory of this script (see resolve()),
# an absolute path can also be given. Default "data".
DATA_ROOT = "data"                  # data root directory (relative to the directory of this script)
# Model name; must be a key registered in cor_core.models.MODEL_REGISTRY, see "Models" in the file header.
# The proposed method (Proposed) is "cs", the reference Baseline is "base". Default "cs".
MODEL_NAME = "cs"                   # see "Models" in the file header
# Main segmentation loss L_seg; a key of cor_core.losses.LOSS_REGISTRY (compared one by one in 4.3.1).
# Default for the main experiments of the paper: "dice".
LOSS_NAME = "dice"                  # dice / bce / combined(Dice+BCE) / focal / tversky / focal_tversky

# Colour-mapping file for multi-class colour annotations (e.g. data/CUMT2533/Multiple_Categories.txt);
# None for binary data.
# When provided, OUT_FEATURES is automatically set to the number of classes in the mapping (including background).
# A relative path is resolved against the directory of this script; for the file format see
# cor_core/colormap.py and data/README.md.
# Paper default None (binary crack segmentation); used only by the 4.3.4 multi-class experiments.
COLOR_MAP_FILE = None

# Auxiliary loss weight w: total = (1 − w)·seg_loss + w·scores (not used by base-type models)
# For the cs model, scores is L_CS; for c / s it is the single-branch redundancy; for aux_* it is the
# auxiliary loss of the respective comparison method.
# Usually in (0, 1); base / {arch}_base / enh_* are trained by train_base and ignore this value,
# but it still appears in the w<COR_WEIGHT> part of the output directory name.
# Paper default 0.1; in 4.3.1 Focal is additionally tested with 0.02, and in 4.4.2 SCD uses 2/3.
COR_WEIGHT = 0.1

# ---------- Network architecture ----------
# Number of input image channels; 3 for RGB images. Paper default 3.
IN_FEATURES = 3
# Number of output channels: 1 for binary segmentation (Sigmoid), number of classes for multi-class
# segmentation (Softmax).
# When COLOR_MAP_FILE is set, main() rewrites it automatically from the colour mapping. Paper default 1.
OUT_FEATURES = 1                    # binary = 1; multi-class = number of classes (including background)
# Number of channels of the first U-Net stage, doubled at each subsequent stage; in 4.3.2 each
# architecture specifies it separately in the script (32 or 64).
# Paper default 32.
INIT_FEATURES = 32                  # number of channels of the first U-Net stage, doubled stage by stage
# Architecture-specific hyperparameter dict for 4.3.2, effective only for {arch}_base / {arch}_cs;
# an empty dict means the architecture's built-in defaults are used
# (an empty dict is converted to None when passed to build_model). Default {}.
BACKBONE_EXTRA = {}                 # 4.3.2 architecture hyperparameters, e.g. {"variant": "T", "img_size": 256}
# Hyperparameter dict specific to 4.4.1 module enhancement, effective only for enh_*; an empty dict
# means the module's built-in defaults are used.
# The hyperparameters actually in effect are read back from the model's enh_hparams and written to
# summary.txt. Default {}.
ENH_EXTRA = {}                      # 4.4 module enhancement hyperparameters
# Range [0, 1); 0 means no Dropout. Paper default 0.1.
DROPOUT_PROB = 0.1                  # Dropout2d probability after the deepest encoder output
# Used only by aux_fcloss (build_model passes it only to aux_* models); positive integer. Default 4.
FCLOSS_FACTOR = 4                   # 4.4 fully connected scaling factor r of FC-Loss
# Used only by aux_scd; range (0, 1]. Default 0.5.
SCD_SAMPLE_RATIO = 0.5              # 4.4 bottleneck channel sampling ratio of SCD

# ---------- CS redundancy constraint ----------
# The following three items are passed to the FRM and take effect for all models with an FRM
# (base-type models also compute c/s but these do not enter the loss).
# NUM_PATCHES: integer greater than 1; grid side length = max(2, int(√NUM_PATCHES)); a perfect
#   square is recommended;
#   4.1.1 compares 16 / 64 / 256 (4×4 / 8×8 / 16×16). Paper default 16.
NUM_PATCHES = 16                    # total number of grid cells of the spatial branch: 16 -> 4×4
# CHANNEL_POOL: positive integer; before computing channel redundancy the feature map is adaptively
# average-pooled to this side length. Paper default 16.
CHANNEL_POOL = 16                   # pooling side length of the channel branch: 16 -> 16×16
# SPATIAL_MIN_DIST: integer ≥1; 1 keeps all grid-cell pairs other than self-pairs, 2 removes the
#   8-neighbourhood.
#   For a 4×4 grid with 2, 78 of the 120 pairs are kept. Paper default 2.
SPATIAL_MIN_DIST = 2                # minimum Chebyshev distance of grid-cell pairs in the spatial branch: 2 = exclude the 8-neighbourhood
# α ∈ [0, 1], effective only for cs / {arch}_cs: L_CS = α·L_C + (1−α)·L_S.
# Default 0.5 for single debugging runs; in the paper each value in {0.3, 0.4, 0.5, 0.6, 0.7} is
# trained and the best is selected by validation-set IoU.
COR_CS_FUSE_ALPHA = 0.5             # CS fusion coefficient α (weight of the channel branch), swept over [0.3, 0.7] in the experiment scripts

# ---------- Training hyperparameters ----------
# Training-set batch size (fixed to 1 for the validation set). Paper default 8.
BATCH_SIZE = 8
# Total number of training epochs. Paper default 200.
NUM_EPOCHS = 200
# Range 1 ~ NUM_EPOCHS; this is not early stopping, training always runs the full NUM_EPOCHS.
# Paper default 200 (selection over the whole run).
PATIENCE = 200                      # save the best weights by validation-set IoU only within the last PATIENCE epochs (=NUM_EPOCHS means the whole run)
# Learning rate of the Adam optimizer (fixed, no learning-rate schedule). Paper default 1e-3.
LR = 1e-3
# Number of DataLoader worker processes; 0 means loading in the main process (the safest on Windows). Default 0.
NUM_WORKERS = 0
# Random seed; fixes Python / NumPy / PyTorch at the same time and enables cuDNN deterministic mode.
# Paper default 42.
RANDOM_SEED = 42
# Use the GPU if True and CUDA is available, otherwise fall back to the CPU. Default True.
USE_CUDA = True

# ---------- Output ----------
# Output directory: <OUTPUT_ROOT>/<DATASET>_<MODEL>_<LOSS>_w<COR_WEIGHT><EXP_SUFFIX>/
# Output root directory; a relative path is resolved against the directory of this script; batch
# scripts change it to output_sec4_* . Default "output".
OUTPUT_ROOT = "output"
# Suffix of the experiment directory name, used to distinguish different settings under the same
# (dataset, model, loss, w),
# e.g. "_S64" in 4.1.1 or "_a0p6" in the CS α sweep. Default "".
EXP_SUFFIX = ""
# Prediction is skipped automatically if test/images does not exist or there are no best weights. Default True.
RUN_PREDICT = True                  # after training, predict test/images with the best weights
# Effective only when RUN_PREDICT is executed and test/labels exists. Default True.
RUN_EVAL = True                     # after prediction, compute metrics against test/labels
# =============================================================================


def set_seed(seed: int):
    """Fix the random seeds (including cuDNN determinism).

    Sets the seeds of Python random, NumPy, PyTorch CPU / all GPUs at the same time, and disables
    cuDNN automatic algorithm selection (benchmark), so that repeated runs of the same configuration
    give results that are as consistent as possible.

    Args:
        seed: random seed; the paper uses RANDOM_SEED=42 throughout.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve(path: str) -> str:
    """Relative path -> absolute path relative to the directory of this script.

    Makes DATA_ROOT / OUTPUT_ROOT independent of the current working directory.

    Args:
        path: absolute path, or path relative to the opensource root directory.

    Returns:
        Normalized absolute path; returned unchanged if the input is already absolute.
    """
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(_ROOT, path))


def main():
    """Run one complete experiment according to the global variables of the configuration section.

    Workflow:
      1. fix the seeds, select the device, and load the multi-class colour mapping if needed;
      2. build the train / val DataLoaders;
      3. build the model from MODEL_NAME and the segmentation loss from LOSS_NAME; the optimizer is Adam;
      4. models with use_cor_loss=True go through train_cor (with the auxiliary term), otherwise train_base;
         both save best_model.pt by validation-set IoU;
      5. predict test/images with the best weights and compute Precision / Recall / F1 / IoU against test/labels;
      6. write the configuration, best validation-set metrics and test-set metrics to summary.txt.

    No arguments, no return value; all results are written to
    <OUTPUT_ROOT>/<DATASET_NAME>_<MODEL_NAME>_<LOSS_NAME>_w<COR_WEIGHT><EXP_SUFFIX>/.
    If the training directory does not exist, the process exits with exit code 1.
    """
    # The colour mapping may rewrite OUT_FEATURES, so it must be declared global
    global OUT_FEATURES
    cs_alpha = float(COR_CS_FUSE_ALPHA)
    # Only cs-type models use α; for the other models it is recorded as None in the summary
    is_cs = MODEL_NAME == "cs" or MODEL_NAME.endswith("_cs")

    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if USE_CUDA and torch.cuda.is_available() else "cpu")

    # Multi-class data: override OUT_FEATURES with the number of classes in the colour mapping (including background)
    color_map = resolve_color_map(COLOR_MAP_FILE, _ROOT)
    if color_map is not None:
        if OUT_FEATURES != color_map.num_classes:
            print(
                f"[Info] OUT_FEATURES {OUT_FEATURES} → {color_map.num_classes} "
                f"(from colour mapping {COLOR_MAP_FILE})"
            )
            OUT_FEATURES = color_map.num_classes
        print(
            f"  classes  : {color_map.num_classes}  "
            + ", ".join(f"{i}:{n}" for i, n in enumerate(color_map.names()))
        )

    # The dataset is split into three fixed subdirectories: train / val / test
    data_dir = resolve(os.path.join(DATA_ROOT, DATASET_NAME))
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_img = os.path.join(data_dir, "test", "images")
    test_lab = os.path.join(data_dir, "test", "labels")

    # The directory naming must match cor_core.exp_runner.exp_dirname; batch scripts read results back based on it
    exp_name = f"{DATASET_NAME}_{MODEL_NAME}_{LOSS_NAME}_w{COR_WEIGHT}{EXP_SUFFIX}"
    save_dir = resolve(os.path.join(OUTPUT_ROOT, exp_name))

    print("=" * 60)
    print("CS redundancy constraint — crack segmentation training")
    print(f"  device   : {device}")
    print(f"  dataset  : {data_dir}")
    print(f"  model    : {MODEL_NAME}")
    print(f"  loss     : {LOSS_NAME}  w={COR_WEIGHT}")
    print(
        f"  frm      : patches={NUM_PATCHES}  "
        f"channel_pool={CHANNEL_POOL}  spatial_min_dist={SPATIAL_MIN_DIST}"
    )
    if is_cs:
        print(f"  cs_alpha : {cs_alpha}")
    print(f"  save_dir : {save_dir}")
    print("=" * 60)

    if not os.path.isdir(train_dir):
        print(f"[Error] Training directory does not exist: {train_dir}")
        sys.exit(1)
    # Create the experiment directory and its model/ and predictions/ subdirectories
    exp = ExperimentRun(save_dir)

    # The training set is shuffled; the validation set uses batch=1 to compute metrics image by image.
    # pin_memory / persistent_workers help when NUM_WORKERS > 0 on Linux GPU servers.
    _pin = bool(USE_CUDA and torch.cuda.is_available() and NUM_WORKERS > 0)
    _persist = dict(persistent_workers=True) if NUM_WORKERS > 0 else {}
    train_loader = DataLoader(
        SegmentationDataset(train_dir, color_map=color_map, num_classes=OUT_FEATURES),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=_pin,
        **_persist,
    )
    val_loader = DataLoader(
        SegmentationDataset(val_dir, color_map=color_map, num_classes=OUT_FEATURES),
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=_pin,
        **_persist,
    )
    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    print(f"  train={n_train}  val={n_val}")

    # use_cor comes from MODEL_REGISTRY and decides whether train_cor or train_base is used below;
    # arguments not accepted by the model constructor are ignored automatically by build_model
    model, use_cor = build_model(
        MODEL_NAME,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        init_features=INIT_FEATURES,
        dropout_prob=DROPOUT_PROB,
        fcloss_factor=FCLOSS_FACTOR,
        scd_sample_ratio=SCD_SAMPLE_RATIO,
        num_patches=NUM_PATCHES,
        channel_pool=CHANNEL_POOL,
        spatial_min_dist=SPATIAL_MIN_DIST,
        cs_fuse_alpha=cs_alpha,
        backbone_extra=BACKBONE_EXTRA or None,
        enh_extra=ENH_EXTRA or None,
    )
    model = model.to(device)
    # If a module enhancement model exposes enh_hparams (the actual hyperparameters after filling in
    # defaults), record those instead
    enh_used = dict(ENH_EXTRA or {})
    _net = getattr(model, "net", None)
    if _net is not None and hasattr(_net, "enh_hparams"):
        enh_used = dict(getattr(_net, "enh_hparams") or {})
    loss_fn = build_loss(LOSS_NAME)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    train_on_gpu = device.type == "cuda"

    # Copy the model source code of this run to model/ for reproducibility
    exp.snapshot_model_code(MODEL_NAME, _ROOT)

    # With an auxiliary term: total loss (1−COR_WEIGHT)·L_seg + COR_WEIGHT·auxiliary term; otherwise L_seg only.
    # Both return a summary containing best_epoch, best_val_iou and other best validation-set metrics
    if use_cor:
        summary = train_cor(
            model,
            train_loader,
            val_loader,
            optimizer,
            loss_fn,
            NUM_EPOCHS,
            PATIENCE,
            exp,
            train_on_gpu,
            COR_WEIGHT,
        )
    else:
        summary = train_base(
            model,
            train_loader,
            val_loader,
            optimizer,
            loss_fn,
            NUM_EPOCHS,
            PATIENCE,
            exp,
            train_on_gpu,
        )

    # Merge the full configuration into the summary and write it to summary.txt, to be read by the
    # summary scripts and the α selection
    summary.update(
        {
            "exp_name": exp_name,
            "model_name": MODEL_NAME,
            "dataset": DATASET_NAME,
            "loss_name": LOSS_NAME,
            "use_cor_loss": use_cor,
            "cor_weight": COR_WEIGHT if use_cor else 0.0,
            "in_features": IN_FEATURES,
            "out_features": OUT_FEATURES,
            "init_features": INIT_FEATURES,
            "backbone_extra": dict(BACKBONE_EXTRA or {}),
            "enh_extra": enh_used,
            "dropout_prob": DROPOUT_PROB,
            "num_patches": NUM_PATCHES,
            "channel_pool": CHANNEL_POOL,
            "spatial_min_dist": SPATIAL_MIN_DIST,
            "cor_cs_fuse_alpha": cs_alpha if is_cs else None,
            "batch_size": BATCH_SIZE,
            "num_epochs": NUM_EPOCHS,
            "patience": PATIENCE,
            "lr": LR,
            "random_seed": RANDOM_SEED,
            "num_workers": NUM_WORKERS,
            "device": str(device),
            "data_root": DATA_ROOT,
            "data_dir": data_dir,
            "color_map_file": COLOR_MAP_FILE,
            "output_root": OUTPUT_ROOT,
            "train_samples": n_train,
            "val_samples": n_val,
            "history_path": exp.history_path,
            "status": "trained",
        }
    )
    # The module enhancement hyperparameters are also expanded item by item as enh_<key> for easy
    # viewing in the summary table
    for _ek, _ev in enh_used.items():
        summary[f"enh_{_ek}"] = _ev

    # ---------- Test-set prediction + evaluation ----------
    # status values: completed (prediction + evaluation done) / predicted (prediction only, test/labels missing) /
    # trained (not predicted) / trained_no_checkpoint (no best weights produced)
    best_path = exp.best_model_path
    if RUN_PREDICT and os.path.isfile(best_path) and os.path.isdir(test_img):
        print("\n===== Test-set prediction =====")
        model.load_state_dict(torch.load(best_path, map_location=device))
        predict(model, test_img, exp.pred_dir, device=device, color_map=color_map)

        if RUN_EVAL and os.path.isdir(test_lab):
            print("\n===== Evaluation =====")
            eval_path = exp.eval_path
            with open(eval_path, "w", encoding="utf-8") as f:
                metrics = evaluate_predictions(
                    exp.pred_dir,
                    test_lab,
                    output_file=f,
                    color_map=color_map,
                    num_classes=OUT_FEATURES,
                )
            print(f"Evaluation written to: {eval_path}")
            summary["eval_path"] = eval_path
            # Test-set average metrics are written to the summary rounded to 6 decimal places
            if metrics:
                summary["test_precision"] = round(float(metrics["avg_precision"]), 6)
                summary["test_recall"] = round(float(metrics["avg_recall"]), 6)
                summary["test_f1"] = round(float(metrics["avg_f1"]), 6)
                summary["test_iou"] = round(float(metrics["avg_iou"]), 6)
            # The number of test samples is counted from the image files in the prediction directory
            if os.path.isdir(exp.pred_dir):
                summary["test_samples"] = sum(
                    1
                    for n in os.listdir(exp.pred_dir)
                    if n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
                )
            summary["status"] = "completed"
        else:
            summary["status"] = "predicted"
    elif not os.path.isfile(best_path):
        print(f"[Warn] Best weights not found: {best_path}")
        summary["status"] = "trained_no_checkpoint"

    exp.save_summary(summary)
    print(f"\nDone → {save_dir}")


if __name__ == "__main__":
    main()
