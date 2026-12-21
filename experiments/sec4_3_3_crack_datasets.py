# -*- coding: utf-8 -*-
"""
§4.3.3  Generalization across crack datasets
============================================

big_crack, CFD118, crack410, DeepCrack, Tunnel200;
U-Net + Dice, Base vs CS on each dataset; CS sweeps α over ALPHA_LIST and α is selected by the
validation-set IoU of each dataset.

Corresponds to the paper: 4.3.3 other crack datasets.

Purpose:
  Test whether the CS redundancy loss is equally effective on binary crack datasets other than CUMT_Crack.
  See data/README.md for the dataset sources and directory structure.

Variables and fixed settings:
  Variable: dataset (5) × method (base / cs); cs additionally sweeps α ∈ {0.3, 0.4, 0.5, 0.6, 0.7},
        and α is selected for each dataset by its own validation-set IoU.
  Fixed: U-Net, Dice, w=0.1, NUM_PATCHES=16, CHANNEL_POOL=16, SPATIAL_MIN_DIST=2,
        Adam lr=1e-3, batch 8, 200 epochs, seed 42, binary output (OUT_FEATURES=1).

Number of runs: 5 datasets × (1 base + 5 α) = 30 training runs; datasets missing under data/ are skipped automatically.

Output directories (OUTPUT_ROOT = output_sec4_3_3_crack_datasets):
  base: <dataset>_base_dice_w0.1/, e.g. DeepCrack_base_dice_w0.1/
  cs  : <dataset>_cs_dice_w0.1_a<α>/, e.g. CFD118_cs_dice_w0.1_a0p7/
  Summary report: sec4_3_3_crack_cross_dice_w0.1/

Usage (from the opensource root directory):
  python experiments/sec4_3_3_crack_datasets.py
This script has no command-line arguments.

Result summary (all written to the report directory):
  ablation_table.csv / ablation_metrics.svg — test-set metrics of all runs (including each α of cs);
  alpha_selection.csv          — α selected for cs of each dataset by validation-set IoU;
  base_vs_cs_selected.csv / .svg — side-by-side two-row comparison of base and cs with the selected α for each dataset
                                   (only datasets for which cs has usable results are included).
  Note: the delta_* columns of generate_comparison_report are always computed relative to the first
  row of the table; to compare base and cs, look at the two adjacent rows of the same dataset.
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from cor_core.ablation_report import generate_comparison_report
from cor_core.exp_runner import exp_dirname, make_report, resolve_output_root, run_grid

from experiments._protocol import (
    COR_WEIGHT,
    base_cfg,
    cs_alpha_jobs,
    select_best_alpha,
    write_alpha_selection,
)

# Main segmentation loss
LOSS_NAME = "dice"
# Output root directory of this section
OUTPUT_ROOT = "output_sec4_3_3_crack_datasets"
# Crack datasets used for the generalization test (directory names under data/); the list order is the row order of the report
CRACK_DATASETS = ["big_crack", "CFD118", "crack410", "DeepCrack", "Tunnel200"]


def build_jobs():
    """Generate 1 base job and 5 cs (α sweep) jobs for each crack dataset, 30 in total."""
    jobs = []
    for ds in CRACK_DATASETS:
        jobs.append({"label": f"{ds}|base", "dataset": ds, "model": "base", "loss": LOSS_NAME})
        jobs.extend(cs_alpha_jobs(f"{ds}|cs", ds, "cs", LOSS_NAME))
    return jobs


def main():
    """Train all jobs, summarize all runs, then select α for each dataset by validation-set IoU and generate the base vs cs comparison.

    Exits with code 1 if no run succeeds.
    """
    print("=" * 60)
    print("§4.3.3  Cross crack datasets")
    print(f"  datasets={CRACK_DATASETS}  loss={LOSS_NAME}  w={COR_WEIGHT}")
    print("=" * 60)

    runs = run_grid(build_jobs(), base_cfg(OUTPUT_ROOT))
    if not runs:
        print("[Warn] No successful experiments (please check the crack dataset directories under data/)")
        sys.exit(1)

    report_name = f"sec4_3_3_crack_cross_{LOSS_NAME}_w{COR_WEIGHT}"
    make_report(
        runs,
        OUTPUT_ROOT,
        report_name,
        title="§4.3.3 Cross crack datasets (Base|CS, all alphas)",
        x_axis_name="Dataset|Mode",
    )

    out_root = resolve_output_root(OUTPUT_ROOT)
    report_dir = os.path.join(out_root, report_name)
    entries = []
    selection = []
    for ds in CRACK_DATASETS:
        # α is selected independently for each dataset; datasets without cs results are not included in the comparison table (their base is not listed either)
        best = select_best_alpha(OUTPUT_ROOT, ds, "cs", LOSS_NAME)
        if best is None:
            continue
        selection.append(dict(best, group=ds))
        entries.append((f"{ds}|base", os.path.join(
            out_root, exp_dirname(ds, "base", LOSS_NAME, COR_WEIGHT))))
        entries.append((f"{ds}|cs", best["exp_dir"]))
    write_alpha_selection(selection, os.path.join(report_dir, "alpha_selection.csv"))
    if entries:
        generate_comparison_report(
            entries,
            report_dir,
            title="§4.3.3 Base vs CS across crack datasets (selected alpha)",
            x_axis_name="Dataset|Mode",
            table_name="base_vs_cs_selected.csv",
            fig_name="base_vs_cs_selected.svg",
        )


if __name__ == "__main__":
    main()
