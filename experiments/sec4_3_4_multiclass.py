# -*- coding: utf-8 -*-
"""
§4.3.4  Multi-class defect segmentation (CUMT2533, S2DS)
========================================================

U-Net + Dice, Base vs CS on each dataset; CS sweeps α over ALPHA_LIST and α is selected by validation-set IoU.
Colour labels are mapped to class indices through data/<dataset>/Multiple_Categories.txt (see data/README.md).

Corresponds to the paper: 4.3.4 multi-class defect datasets.

Purpose:
  Test whether the CS redundancy loss remains effective when extended from binary crack segmentation
  to multi-class defect segmentation.
  CUMT2533 is a self-built tunnel defect dataset (crack, water leakage, spalling), and S2DS is a
  public structural defect dataset.

Variables and fixed settings:
  Variable: dataset (2) × method (base / cs); cs additionally sweeps α ∈ {0.3, 0.4, 0.5, 0.6, 0.7},
        and α is selected for each dataset by its own validation-set IoU.
  Set per dataset: OUT_FEATURES (4 for CUMT2533, 7 for S2DS, including background) and COLOR_MAP_FILE;
        after loading the colour mapping, run_train uses the number of classes in the mapping.
  Fixed: U-Net, Dice, w=0.1, NUM_PATCHES=16, CHANNEL_POOL=16, SPATIAL_MIN_DIST=2,
        Adam lr=1e-3, batch 8, 200 epochs, seed 42.

Number of runs: 2 datasets × (1 base + 5 α) = 12 training runs.

Output directories (OUTPUT_ROOT = output_sec4_3_4_multiclass):
  base: <dataset>_base_dice_w0.1/, e.g. CUMT2533_base_dice_w0.1/
  cs  : <dataset>_cs_dice_w0.1_a<α>/, e.g. S2DS_cs_dice_w0.1_a0p4/
  Summary report: sec4_3_4_multiclass_w0.1/

Usage (from the opensource root directory):
  python experiments/sec4_3_4_multiclass.py
This script has no command-line arguments.

Result summary (all written to the report directory):
  ablation_table.csv / ablation_metrics.svg — test-set metrics of all runs (including each α of cs);
  alpha_selection.csv          — α selected for cs of each dataset by validation-set IoU;
  base_vs_cs_selected.csv / .svg — side-by-side two-row comparison of base and cs with the selected α for each dataset
                                   (only datasets for which cs has usable results are included).
  The delta_* columns are computed relative to the first row of the table; to compare base and cs,
  look at the two adjacent rows of the same dataset.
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
OUTPUT_ROOT = "output_sec4_3_4_multiclass"

# Multi-class dataset configuration:
#   name         — directory name under data/;
#   out_features — number of output classes (including background), written to run_train.OUT_FEATURES;
#   color_map    — colour-mapping file (relative to the opensource root directory), written to run_train.COLOR_MAP_FILE.
MULTICLASS_DATASETS = [
    {"name": "CUMT2533", "out_features": 4, "color_map": "data/CUMT2533/Multiple_Categories.txt"},
    {"name": "S2DS", "out_features": 7, "color_map": "data/S2DS/Multiple_Categories.txt"},
]


def build_jobs():
    """Generate 1 base job and 5 cs (α sweep) jobs for each multi-class dataset, 12 in total.

    Returns:
        List of jobs; each job carries the out_features and COLOR_MAP_FILE of its dataset.
    """
    jobs = []
    for item in MULTICLASS_DATASETS:
        name = item["name"]
        # out_features is passed in by run_grid as OUT_FEATURES; COLOR_MAP_FILE directly overrides the run_train variable of the same name
        common = {"out_features": int(item["out_features"]), "COLOR_MAP_FILE": item["color_map"]}
        jobs.append(dict({"label": f"{name}|base", "dataset": name, "model": "base",
                          "loss": LOSS_NAME}, **common))
        jobs.extend(cs_alpha_jobs(f"{name}|cs", name, "cs", LOSS_NAME, **common))
    return jobs


def main():
    """Train all jobs, summarize all runs, then select α for each dataset by validation-set IoU and generate the base vs cs comparison.

    Exits with code 1 if no run succeeds.
    """
    print("=" * 60)
    print("§4.3.4  Multi-class datasets Base vs CS")
    print(f"  datasets={[d['name'] for d in MULTICLASS_DATASETS]}")
    print("=" * 60)

    runs = run_grid(build_jobs(), base_cfg(OUTPUT_ROOT))
    if not runs:
        print("[Error] No successful experiments (please check data/CUMT2533 and data/S2DS)")
        sys.exit(1)

    report_name = f"sec4_3_4_multiclass_w{COR_WEIGHT}"
    make_report(
        runs,
        OUTPUT_ROOT,
        report_name,
        title="§4.3.4 Multiclass (Base|CS, all alphas)",
        x_axis_name="Dataset|Mode",
    )

    out_root = resolve_output_root(OUTPUT_ROOT)
    report_dir = os.path.join(out_root, report_name)
    entries = []
    selection = []
    for item in MULTICLASS_DATASETS:
        name = item["name"]
        # α is selected independently for each dataset; datasets without cs results are not included in the comparison table
        best = select_best_alpha(OUTPUT_ROOT, name, "cs", LOSS_NAME)
        if best is None:
            continue
        selection.append(dict(best, group=name))
        entries.append((f"{name}|base", os.path.join(
            out_root, exp_dirname(name, "base", LOSS_NAME, COR_WEIGHT))))
        entries.append((f"{name}|cs", best["exp_dir"]))
    write_alpha_selection(selection, os.path.join(report_dir, "alpha_selection.csv"))
    if entries:
        generate_comparison_report(
            entries,
            report_dir,
            title="§4.3.4 Base vs CS on multiclass datasets (selected alpha)",
            x_axis_name="Dataset|Mode",
            table_name="base_vs_cs_selected.csv",
            fig_name="base_vs_cs_selected.svg",
        )


if __name__ == "__main__":
    main()
