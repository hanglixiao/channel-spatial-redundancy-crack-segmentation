# -*- coding: utf-8 -*-
"""
§4.3.1  Compatibility of CS with typical segmentation losses
============================================================

Losses: bce / combined / dice / focal / tversky / focal_tversky.
Each loss compares Base vs CS; CS sweeps α over ALPHA_LIST and α is selected by validation-set IoU.
An additional group with w=0.02 is run for Focal.

Corresponds to the paper: 4.3.1 combination with other loss functions.

Purpose:
  Verify that the CS redundancy loss can be combined with different main segmentation losses L_seg,
  rather than being applicable only to Dice.
  Correspondence between loss names and the paper: bce=BCE, combined=Dice+BCE, dice=Dice, focal=Focal,
  tversky=Tversky, focal_tversky=Focal-Tversky.

Variables and fixed settings:
  Variable: main segmentation loss (6 kinds) × method (base / cs); cs additionally sweeps α ∈ {0.3, 0.4, 0.5, 0.6, 0.7}.
        For Focal, an extra group of base + cs is run with w=0.02 (FOCAL_ALT_WEIGHT).
  Fixed: CUMT_Crack, U-Net, NUM_PATCHES=16, CHANNEL_POOL=16, SPATIAL_MIN_DIST=2,
        Adam lr=1e-3, batch 8, 200 epochs, seed 42; w=0.1 except for the additional Focal group.
  The base model does not use w, so the base in the focal_alt group has the same training setting as
  the focal base with w=0.1; only the w in the output directory name differs.

Number of runs: 6 losses × (1 base + 5 α) = 36, plus 1 base + 5 α for Focal w=0.02 = 6, 42 training runs in total.

Output directories (OUTPUT_ROOT = output_sec4_3_1_loss_compat):
  base: CUMT_Crack_base_<loss>_w<w>/, e.g. CUMT_Crack_base_focal_w0.1/
  cs  : CUMT_Crack_cs_<loss>_w<w>_a<α>/, e.g. CUMT_Crack_cs_tversky_w0.1_a0p4/,
        CUMT_Crack_cs_focal_w0.02_a0p5/
  Summary report: sec4_3_1_loss_compat_CUMT_Crack_w0.1/

Usage (from the opensource root directory):
  python experiments/sec4_3_1_loss_compat.py
This script has no command-line arguments.

Result summary (all written to the report directory):
  ablation_table.csv / ablation_metrics.svg — test-set metrics of all 42 runs;
  alpha_selection.csv    — α selected for cs by validation-set IoU under each (loss, w) setting;
  loss_pair_table.csv    — one row per (loss, w): base metrics, metrics of cs with the selected α, and Δ (cs − base);
  cs_across_losses.csv / .svg — comparison of cs with the selected α across the 6 losses at w=0.1.
"""
from __future__ import annotations

import csv
import os
import sys
from io import StringIO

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
# Output root directory of this section
OUTPUT_ROOT = "output_sec4_3_1_loss_compat"
# Main segmentation losses to compare (keys of cor_core.losses.LOSS_REGISTRY); combined is Dice+BCE
LOSS_LIST = ["bce", "combined", "dice", "focal", "tversky", "focal_tversky"]
# Redundancy weight w used by the additional Focal group
FOCAL_ALT_WEIGHT = 0.02


def _loss_jobs(losses, cor_weight: float, tag: str = ""):
    """Generate base + cs (α sweep) jobs for the given list of losses.

    Args:
        losses: list of main segmentation loss names.
        cor_weight: redundancy weight w, written to the COR_WEIGHT of each job (it also determines the w in the directory name).
        tag: report label prefix used to distinguish additional groups (e.g. "focal_alt"); no prefix if empty.

    Returns:
        A list made of 1 base job + 5 cs jobs per loss.
    """
    jobs = []
    prefix = f"{tag}|" if tag else ""
    for loss in losses:
        jobs.append(
            {
                "label": f"{prefix}base|{loss}|w{cor_weight}",
                "dataset": DATASET_NAME,
                "model": "base",
                "loss": loss,
                "COR_WEIGHT": cor_weight,
            }
        )
        jobs.extend(
            cs_alpha_jobs(
                f"{prefix}cs|{loss}|w{cor_weight}",
                DATASET_NAME,
                "cs",
                loss,
                COR_WEIGHT=cor_weight,
            )
        )
    return jobs


def build_jobs():
    """Generate all jobs of this section: 36 jobs for the 6 losses at w=0.1 + 6 jobs for Focal at w=0.02."""
    jobs = _loss_jobs(LOSS_LIST, COR_WEIGHT)
    jobs.extend(_loss_jobs(["focal"], FOCAL_ALT_WEIGHT, tag="focal_alt"))
    return jobs


def _write_loss_pair_csv(out_root, report_dir, settings):
    """settings: [(loss, cor_weight, best_cs_dict_or_None)]

    Write loss_pair_table.csv: one row per (loss, w); the columns are the
    Precision / Recall / F1 / IoU of base and of cs with the selected α, plus delta_* (cs − base).
    Missing metrics are left empty.

    Args:
        out_root: absolute path of the output root directory of this section, used to locate the base run directories.
        report_dir: report directory into which the table is written.
        settings: each item is (loss name, w, return value of select_best_alpha or None).
    """
    path = os.path.join(report_dir, "loss_pair_table.csv")
    fields = ["loss", "w", "cs_alpha"]
    for m in ("base", "cs"):
        for k in METRIC_KEYS:
            fields.append(f"{m}_{k}")
    for k in METRIC_KEYS:
        fields.append(f"delta_{k}")

    # Write to an in-memory buffer first so that it can be both saved to disk and printed
    buf = StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for loss, cor_weight, best in settings:
        row = {"loss": loss, "w": cor_weight, "cs_alpha": "" if best is None else best["alpha"]}
        # The base directory has no α suffix; cs uses the run directory of the selected α
        base_m = _parse_eval_file(
            os.path.join(out_root, exp_dirname(DATASET_NAME, "base", loss, cor_weight),
                         "evaluation_metrics.txt")
        )
        cs_m = None if best is None else _parse_eval_file(
            os.path.join(best["exp_dir"], "evaluation_metrics.txt")
        )
        for tag, metrics in (("base", base_m), ("cs", cs_m)):
            for k in METRIC_KEYS:
                v = None if metrics is None else metrics.get(k)
                row[f"{tag}_{k}"] = "" if v is None else f"{v:.4f}"
        for k in METRIC_KEYS:
            if base_m and cs_m and base_m.get(k) is not None and cs_m.get(k) is not None:
                row[f"delta_{k}"] = f"{cs_m[k] - base_m[k]:+.4f}"
            else:
                row[f"delta_{k}"] = ""
        w.writerow(row)

    text = buf.getvalue()
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write(text)
    print(text)
    print(f"Loss comparison table: {path}")


def main():
    """Train all jobs, summarize all runs, select α for each (loss, w), and write the base vs cs comparison table.

    Exits with code 1 if no run succeeds.
    """
    print("=" * 60)
    print("§4.3.1  CS × segmentation losses (w=0.1; Focal additionally run with w=0.02)")
    print(f"  dataset={DATASET_NAME}")
    print("=" * 60)

    runs = run_grid(build_jobs(), base_cfg(OUTPUT_ROOT))
    if not runs:
        print(f"[Error] No successful experiments (please check data/{DATASET_NAME})")
        sys.exit(1)

    report_name = f"sec4_3_1_loss_compat_{DATASET_NAME}_w{COR_WEIGHT}"
    make_report(
        runs,
        OUTPUT_ROOT,
        report_name,
        title="§4.3.1 Loss compatibility (Base vs CS, all alphas)",
        x_axis_name="Mode|Loss",
    )

    out_root = resolve_output_root(OUTPUT_ROOT)
    report_dir = os.path.join(out_root, report_name)
    os.makedirs(report_dir, exist_ok=True)

    # 7 (loss, w) settings: 6 losses @ w=0.1 + focal @ w=0.02; α is selected for each by validation-set IoU
    settings = [(loss, COR_WEIGHT) for loss in LOSS_LIST] + [("focal", FOCAL_ALT_WEIGHT)]
    resolved = []
    selection = []
    for loss, cw in settings:
        best = select_best_alpha(OUTPUT_ROOT, DATASET_NAME, "cs", loss, cor_weight=cw)
        resolved.append((loss, cw, best))
        if best is not None:
            selection.append(dict(best, group=f"{loss}|w{cw}"))
    write_alpha_selection(selection, os.path.join(report_dir, "alpha_selection.csv"))
    _write_loss_pair_csv(out_root, report_dir, resolved)

    # The cross-loss comparison uses only the w=0.1 settings, excluding the additional Focal group
    cs_entries = [
        (loss, best["exp_dir"])
        for loss, cw, best in resolved
        if cw == COR_WEIGHT and best is not None
    ]
    if cs_entries:
        generate_comparison_report(
            cs_entries,
            report_dir,
            title="§4.3.1 CS across losses (selected alpha)",
            x_axis_name="Loss",
            table_name="cs_across_losses.csv",
            fig_name="cs_across_losses.svg",
        )


if __name__ == "__main__":
    main()
