# -*- coding: utf-8 -*-
"""
§4.3.2  Base vs CS on ten segmentation architectures
====================================================

FCN-8s, SegNet, DeepLabV3+, PSPNet, U-Net++, Att-UNet,
Trans-UNet, Swin-UNet, Mask2Former, VM-UNet (Tiny).
CUMT_Crack + Dice + w=0.1, batch 8; CS sweeps α over ALPHA_LIST and α is selected by validation-set IoU.

The selective scan of VM-UNet uses Triton kernels on the GPU and requires Linux + a CUDA build of
PyTorch (which ships with triton);
on the CPU there is only a step-by-step loop reference implementation, which is suitable only for
shape checks and cannot be used for training.

Corresponds to the paper: 4.3.2 different network architectures.

Purpose:
  Verify that the CS redundancy loss does not depend on U-Net and generalizes to different types of
  segmentation networks, such as convolutional, attention-based, Transformer and Mamba networks.
  Each architecture attaches the FRM at 5 scales of the original network's encoder:
  {arch}_base is trained with Dice only (redundancy is only recorded, not added to the loss), and
  {arch}_cs adds L_CS.

Variables and fixed settings:
  Variable: architecture (10 kinds, see BACKBONE_EXPERIMENTS) × method (base / cs);
        cs additionally sweeps α ∈ {0.3, 0.4, 0.5, 0.6, 0.7}.
        INIT_FEATURES and BACKBONE_EXTRA are set separately for each architecture (see BACKBONE_EXPERIMENTS).
  Fixed: CUMT_Crack, Dice, w=0.1, NUM_PATCHES=16, CHANNEL_POOL=16, SPATIAL_MIN_DIST=2,
        Adam lr=1e-3, batch 8, 200 epochs, seed 42.

Number of runs: 1 base + 5 α = 6 per architecture, 60 training runs in total for the 10 architectures
(correspondingly fewer when only some architectures are selected on the command line).

Output directories (OUTPUT_ROOT = output_sec4_3_2_architectures):
  base: CUMT_Crack_<key>_base_dice_w0.1/, e.g. CUMT_Crack_fcn8s_base_dice_w0.1/
  cs  : CUMT_Crack_<key>_cs_dice_w0.1_a<α>/, e.g. CUMT_Crack_swinunet_cs_dice_w0.1_a0p5/
  Summary report: sec4_3_2_CUMT_Crack_backbone_dice_w0.1/

Command-line arguments (sys.argv is parsed directly, not argparse):
  no arguments    train and summarize all 10 architectures;
  <key> ...       process only the specified architectures; keys are case-insensitive, choices:
                  fcn8s deeplabv3 pspnet unetpp att_unet transunet swinunet
                  mask2former segnet vmunet; an unknown key causes an error exit;
  --report        do not train, only generate the summary from existing result directories (can be
                  combined with keys to summarize only those architectures).

Usage (from the opensource root directory):
  python experiments/sec4_3_2_architectures.py                   # all ten architectures
  python experiments/sec4_3_2_architectures.py vmunet            # run VM-UNet only
  python experiments/sec4_3_2_architectures.py fcn8s segnet      # any selection of architectures

  python experiments/sec4_3_2_architectures.py --report          # do not train, only summarize existing results

The 6 training runs (Base + 5 α) of each architecture are independent of each other, so the
architectures can be split across two GPUs and run in parallel, for example:
  CUDA_VISIBLE_DEVICES=0 python experiments/sec4_3_2_architectures.py vmunet transunet swinunet ...
  CUDA_VISIBLE_DEVICES=1 python experiments/sec4_3_2_architectures.py mask2former fcn8s ...
After both groups finish, run --report to generate the complete comparison table of the ten architectures.
(CUDA_VISIBLE_DEVICES=... is Linux shell syntax; in Windows PowerShell first run
 $env:CUDA_VISIBLE_DEVICES="0" and then run the script.)

Result summary (all written to the report directory):
  ablation_table.csv / ablation_metrics.svg — test-set metrics of all runs involved this time (including each α of cs);
  alpha_selection.csv        — α selected for cs of each architecture by validation-set IoU;
  backbone_pair_table.csv    — one row per architecture: base metrics, metrics of cs with the selected α, and Δ (cs − base);
  cs_across_architectures.csv / .svg — comparison of cs with the selected α across architectures.
"""
from __future__ import annotations

import csv
import os
import sys
from io import StringIO
from typing import Any, Dict, List, Optional, Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from cor_core.ablation_report import METRIC_KEYS, _parse_eval_file, generate_comparison_report
from cor_core.exp_runner import exp_dirname, make_report, resolve_output_root, run_grid

from experiments._protocol import (
    COR_WEIGHT,
    base_cfg,
    cs_alpha_jobs,
    select_best_alpha,
    write_alpha_selection,
)

# Main experiment dataset
DATASET_NAME = "CUMT_Crack"
# Main segmentation loss
LOSS_NAME = "dice"
# Output root directory of this section
OUTPUT_ROOT = "output_sec4_3_2_architectures"
# Training batch size shared by all architectures (same as the unified protocol; listed separately so it can be adjusted when GPU memory is insufficient)
BATCH_SIZE = 8

# Configuration table of the ten architectures; fields of each item:
#   key            — model name prefix; the actual model names are <key>_base / <key>_cs, and it is
#                    also the architecture key selectable on the command line;
#   display        — architecture name shown in the report;
#   init_features  — first-stage / base number of channels written to run_train.INIT_FEATURES;
#   backbone_extra — architecture-specific hyperparameters written to run_train.BACKBONE_EXTRA
#                    (e.g. number of Transformer layers, window size, whether to load pretrained weights).
# The list order is the training order and the row order in the report.
BACKBONE_EXPERIMENTS: List[Dict[str, Any]] = [
    {"key": "fcn8s", "display": "FCN-8s", "init_features": 64, "backbone_extra": {}},
    {
        "key": "deeplabv3",
        "display": "DeepLab V3+",
        "init_features": 32,
        "backbone_extra": {"pretrained": False},
    },
    {
        "key": "pspnet",
        "display": "PSPNet",
        "init_features": 32,
        "backbone_extra": {"backbone": "resnet50", "pretrained": False, "output_stride": 8},
    },
    {"key": "unetpp", "display": "U-Net++", "init_features": 32, "backbone_extra": {}},
    {"key": "att_unet", "display": "Att-UNet", "init_features": 32, "backbone_extra": {}},
    {
        "key": "transunet",
        "display": "Trans-UNet",
        "init_features": 64,
        "backbone_extra": {
            "features": 64,
            "img_size": 256,
            "patch_size": 16,
            "transformer_dim": 512,
            "transformer_layers": 8,
            "transformer_heads": 8,
        },
    },
    {
        "key": "swinunet",
        "display": "Swin-UNet",
        "init_features": 32,
        "backbone_extra": {"variant": "T", "img_size": 256, "patch_size": 4, "window_size": 8},
    },
    {
        "key": "mask2former",
        "display": "Mask2Former",
        "init_features": 32,
        "backbone_extra": {
            "variant": "T",
            "base": 64,
            "hidden_dim": 256,
            "num_queries": 20,
            "num_decoder_layers": 6,
            "num_heads": 8,
        },
    },
    {"key": "segnet", "display": "SegNet", "init_features": 32, "backbone_extra": {}},
    {
        "key": "vmunet",
        "display": "VM-UNet",
        "init_features": 32,
        "backbone_extra": {"variant": "T", "img_size": 256, "patch_size": 4, "d_state": 16},
    },
]


def select_entries(keys: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Filter by architecture key (None / empty -> all).

    Args:
        keys: sequence of architecture keys given on the command line; case and leading/trailing whitespace are ignored.

    Returns:
        The selected items of BACKBONE_EXPERIMENTS, keeping the original order of the table (independent of the order of keys).

    Raises:
        SystemExit: keys contains an unregistered architecture key.
    """
    if not keys:
        return list(BACKBONE_EXPERIMENTS)
    wanted = [k.lower().strip() for k in keys]
    known = {e["key"] for e in BACKBONE_EXPERIMENTS}
    unknown = [k for k in wanted if k not in known]
    if unknown:
        raise SystemExit(f"Unknown architecture key: {unknown}; choices: {sorted(known)}")
    return [e for e in BACKBONE_EXPERIMENTS if e["key"] in wanted]


def _job_overrides(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Convert one architecture configuration item into a run_train configuration override dict.

    Args:
        entry: one item of BACKBONE_EXPERIMENTS.

    Returns:
        A dict containing INIT_FEATURES (default 32), BACKBONE_EXTRA (a copy) and BATCH_SIZE,
        merged into the configuration by run_grid as the overrides field of the job.
    """
    return {
        "INIT_FEATURES": entry.get("init_features", 32),
        "BACKBONE_EXTRA": dict(entry.get("backbone_extra") or {}),
        "BATCH_SIZE": BATCH_SIZE,
    }


def build_jobs(entries: Optional[List[Dict[str, Any]]] = None):
    """Generate base + cs (α sweep) jobs for the selected architectures.

    Args:
        entries: return value of select_entries; all of BACKBONE_EXPERIMENTS is used if None.

    Returns:
        1 <key>_base job + 5 <key>_cs jobs (EXP_SUFFIX=_a<α>) per architecture;
        the architecture hyperparameters are passed in through the overrides field.
    """
    jobs = []
    for entry in entries if entries is not None else BACKBONE_EXPERIMENTS:
        key, display = entry["key"], entry["display"]
        overrides = _job_overrides(entry)
        jobs.append(
            {
                "label": f"{display}|base",
                "dataset": DATASET_NAME,
                "model": f"{key}_base",
                "loss": LOSS_NAME,
                "overrides": overrides,
            }
        )
        jobs.extend(
            cs_alpha_jobs(f"{display}|cs", DATASET_NAME, f"{key}_cs", LOSS_NAME, overrides=overrides)
        )
    return jobs


def _write_backbone_pair_csv(resolved, out_root: str, report_dir: str) -> None:
    """resolved: [(display, base_key, cs_key, best_cs_dict_or_None)]

    Write backbone_pair_table.csv: one row per architecture; the columns are the
    Precision / Recall / F1 / IoU of base and of cs with the selected α, plus delta_* (cs − base).
    Missing metrics are left empty.

    Args:
        resolved: each item is (display name, base model name, cs model name, return value of select_best_alpha or None).
        out_root: absolute path of the output root directory of this section, used to locate the base run directories.
        report_dir: report directory into which the table is written.
    """
    path = os.path.join(report_dir, "backbone_pair_table.csv")
    fields = ["backbone", "base_model", "cs_model", "cs_alpha"]
    for m in ("base", "cs"):
        for k in METRIC_KEYS:
            fields.append(f"{m}_{k}")
    for k in METRIC_KEYS:
        fields.append(f"delta_{k}")

    buf = StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for display, base_key, cs_key, best in resolved:
        row = {
            "backbone": display,
            "base_model": base_key,
            "cs_model": cs_key,
            "cs_alpha": "" if best is None else best["alpha"],
        }
        bm = _parse_eval_file(
            os.path.join(out_root, exp_dirname(DATASET_NAME, base_key, LOSS_NAME, COR_WEIGHT),
                         "evaluation_metrics.txt")
        )
        cm = None if best is None else _parse_eval_file(
            os.path.join(best["exp_dir"], "evaluation_metrics.txt")
        )
        for tag, metrics in (("base", bm), ("cs", cm)):
            for k in METRIC_KEYS:
                v = None if metrics is None else metrics.get(k)
                row[f"{tag}_{k}"] = "" if v is None else f"{v:.4f}"
        for k in METRIC_KEYS:
            if bm and cm and bm.get(k) is not None and cm.get(k) is not None:
                row[f"delta_{k}"] = f"{cm[k] - bm[k]:+.4f}"
            else:
                row[f"delta_{k}"] = ""
        w.writerow(row)

    text = buf.getvalue()
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write(text)
    print(text)
    print(f"Backbone comparison table: {path}")


def main(argv: Optional[Sequence[str]] = None):
    """Parse the command line, train (or only summarize) the selected architectures, select α for each architecture and write the comparison table.

    Args:
        argv: argument list; sys.argv[1:] is read if None. All arguments other than "--report" are treated as architecture keys.

    Exits with code 1 if no run succeeds (or, with --report, if there are no jobs at all).
    """
    args = list(sys.argv[1:] if argv is None else argv)
    report_only = "--report" in args
    entries = select_entries([a for a in args if a != "--report"])
    jobs = build_jobs(entries)
    print("=" * 60)
    print(f"§4.3.2  {len(entries)} architectures Base vs CS{' (summary only)' if report_only else ''}")
    print(f"  archs={[e['key'] for e in entries]}")
    print(f"  dataset={DATASET_NAME}  loss={LOSS_NAME}  w={COR_WEIGHT}  batch={BATCH_SIZE}")
    print("=" * 60)

    # --report: do not train, directly build the existing result directory of each job by the naming rule; otherwise train one by one
    if report_only:
        runs = [
            {
                "label": j["label"],
                "exp_name": exp_dirname(
                    DATASET_NAME, j["model"], LOSS_NAME,
                    j.get("COR_WEIGHT", COR_WEIGHT), j.get("EXP_SUFFIX", ""),
                ),
            }
            for j in jobs
        ]
    else:
        runs = run_grid(jobs, base_cfg(OUTPUT_ROOT))
    if not runs:
        print("[Error] No successful experiments (please check the data and the model registry)")
        sys.exit(1)

    out_root = resolve_output_root(OUTPUT_ROOT)
    report_name = f"sec4_3_2_{DATASET_NAME}_backbone_{LOSS_NAME}_w{COR_WEIGHT}"
    report_dir = os.path.join(out_root, report_name)
    os.makedirs(report_dir, exist_ok=True)

    make_report(
        runs,
        OUTPUT_ROOT,
        report_name,
        title="§4.3.2 Base vs CS across architectures (all alphas)",
        x_axis_name="Architecture|Mode",
    )

    # α is selected independently for each architecture by validation-set IoU
    resolved = []
    selection = []
    for e in entries:
        base_key, cs_key = f"{e['key']}_base", f"{e['key']}_cs"
        best = select_best_alpha(OUTPUT_ROOT, DATASET_NAME, cs_key, LOSS_NAME)
        resolved.append((e["display"], base_key, cs_key, best))
        if best is not None:
            selection.append(dict(best, group=e["display"]))
    write_alpha_selection(selection, os.path.join(report_dir, "alpha_selection.csv"))
    _write_backbone_pair_csv(resolved, out_root, report_dir)

    cs_entries = [(d, best["exp_dir"]) for d, _b, _c, best in resolved if best is not None]
    if cs_entries:
        generate_comparison_report(
            cs_entries,
            report_dir,
            title="§4.3.2 CS across architectures (selected alpha)",
            x_axis_name="Architecture",
            table_name="cs_across_architectures.csv",
            fig_name="cs_across_architectures.svg",
        )


if __name__ == "__main__":
    main()
