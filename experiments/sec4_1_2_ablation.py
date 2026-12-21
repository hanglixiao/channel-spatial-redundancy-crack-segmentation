# -*- coding: utf-8 -*-
"""
§4.1.2  Ablation of redundancy dimensions (Baseline / C / S / CS)
=================================================================

CUMT_Crack + U-Net + Dice + w=0.1; see _protocol.py for the unified protocol.
CS is trained separately for each α∈ALPHA_LIST, the α with the highest validation-set IoU is
selected, and the test-set metrics of that run are reported.

Corresponds to the paper: 4.1.2 ablation experiments.

Purpose:
  Examine separately the effect of the channel redundancy constraint, the spatial redundancy
  constraint, and their joint constraint (the proposed method, Proposed).
  Four methods:
    base — U-Net, Dice loss only (Baseline);
    c    — Base + channel redundancy L_C only;
    s    — Base + spatial redundancy L_S only;
    cs   — Base + L_CS = α·L_C + (1−α)·L_S (the proposed method).

Variables and fixed settings:
  Variable: model (base / c / s / cs); cs additionally sweeps α ∈ {0.3, 0.4, 0.5, 0.6, 0.7}.
  Fixed: CUMT_Crack, Dice, w=0.1, NUM_PATCHES=16, CHANNEL_POOL=16, SPATIAL_MIN_DIST=2,
        Adam lr=1e-3, batch 8, 200 epochs, seed 42.

Number of runs: 3 (base / c / s) + 5 (5 α values of cs) = 8 training runs.

Output directories (OUTPUT_ROOT = output_sec4_1_2_ablation):
  base / c / s: CUMT_Crack_<model>_dice_w0.1/, e.g. CUMT_Crack_c_dice_w0.1/
  cs          : CUMT_Crack_cs_dice_w0.1_a<α>/, e.g. CUMT_Crack_cs_dice_w0.1_a0p6/
  Summary report: sec4_1_2_CUMT_Crack_ablation_dice_w0.1/

Usage (from the opensource root directory):
  python experiments/sec4_1_2_ablation.py
This script has no command-line arguments.

Result summary (all written to the report directory):
  ablation_table.csv / ablation_metrics.svg — test-set metrics of all 8 runs (including each α of cs);
  alpha_selection.csv                       — α selected for cs by validation-set IoU;
  ablation_selected.csv / .svg              — four-row comparison of base / c / s / cs (selected α),
                                              delta_* is the change relative to base.
  The Baseline and Proposed results in 4.4.1 / 4.4.2 are also taken from this section.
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
    ALPHA_LIST,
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
OUTPUT_ROOT = "output_sec4_1_2_ablation"
# Models that do not involve α and are trained once each; cs is swept over α separately
MODELS_SINGLE = ["base", "c", "s"]


def build_jobs():
    """Generate the list of ablation jobs.

    Returns:
        1 job each for base / c / s, plus the 5 α jobs of cs expanded by cs_alpha_jobs, 8 in total.
    """
    jobs = [
        {
            "label": m,
            "dataset": DATASET_NAME,
            "model": m,
            "loss": LOSS_NAME,
        }
        for m in MODELS_SINGLE
    ]
    jobs.extend(cs_alpha_jobs("cs", DATASET_NAME, "cs", LOSS_NAME))
    return jobs


def main():
    """Train all ablation jobs, summarize all runs, then select α for cs by validation-set IoU and generate the four-method comparison table.

    Exits with code 1 if no run succeeds; if all summary.txt files of cs are missing, only the summary of all runs is produced.
    """
    print("=" * 60)
    print("§4.1.2  Ablation: Base / C / S / CS (α sweep for CS)")
    print(f"  dataset={DATASET_NAME}  loss={LOSS_NAME}  w={COR_WEIGHT}")
    print(f"  CS alpha_list={ALPHA_LIST}")
    print("=" * 60)

    runs = run_grid(build_jobs(), base_cfg(OUTPUT_ROOT))
    if not runs:
        print(f"[Error] No successful experiments (please check data/{DATASET_NAME})")
        sys.exit(1)

    # Step 1: summary of the test-set metrics of all runs (including each α of cs)
    report_name = f"sec4_1_2_{DATASET_NAME}_ablation_{LOSS_NAME}_w{COR_WEIGHT}"
    make_report(
        runs,
        OUTPUT_ROOT,
        report_name,
        title="§4.1.2 Ablation Base/C/S/CS (alpha sweep)",
        x_axis_name="Method",
    )

    out_root = resolve_output_root(OUTPUT_ROOT)
    report_dir = os.path.join(out_root, report_name)
    # Step 2: select α for cs using only the validation-set best_val_iou
    best = select_best_alpha(OUTPUT_ROOT, DATASET_NAME, "cs", LOSS_NAME)
    if best is None:
        print("[Warn] No summary.txt found for CS; cannot select α")
        return
    write_alpha_selection(
        [dict(best, group="cs")], os.path.join(report_dir, "alpha_selection.csv")
    )

    # Step 3: base / c / s and cs with the selected α form the four-row comparison table (base in the first row, as the Δ reference)
    entries = [
        (m, os.path.join(out_root, exp_dirname(DATASET_NAME, m, LOSS_NAME, COR_WEIGHT)))
        for m in MODELS_SINGLE
    ]
    entries.append((f"cs(α={best['alpha']})", best["exp_dir"]))
    generate_comparison_report(
        entries,
        report_dir,
        title="§4.1.2 Ablation Base/C/S/CS (selected alpha)",
        x_axis_name="Method",
        table_name="ablation_selected.csv",
        fig_name="ablation_selected.svg",
    )


if __name__ == "__main__":
    main()
