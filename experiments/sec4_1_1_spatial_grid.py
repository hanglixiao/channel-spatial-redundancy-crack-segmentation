# -*- coding: utf-8 -*-
"""
§4.1.1  Spatial-redundancy grid size (4×4 / 8×8 / 16×16)
========================================================

Dataset CUMT_Crack, backbone U-Net, main loss Dice, redundancy weight w=0.1.
Only NUM_PATCHES is changed (16 / 64 / 256), using the spatial-branch model S.

Corresponds to the paper: 4.1.1 spatial grid size.

Purpose:
  Examine how the grid granularity of spatial redundancy s affects segmentation, and provide
  the basis for using a 4×4 grid (NUM_PATCHES=16) throughout the method. To exclude the
  channel branch, only the spatial-redundancy model S is used.

Variables and fixed settings:
  Variable: NUM_PATCHES ∈ {16, 64, 256}, i.e. 4×4 / 8×8 / 16×16 grids.
  Fixed: model s (U-Net + spatial redundancy L_S only), Dice loss, w=0.1, SPATIAL_MIN_DIST=2,
        CHANNEL_POOL=16 (the S-model loss has no channel term), Adam lr=1e-3, batch 8, 200 epochs, seed 42
        (all other settings follow the unified protocol in _protocol.base_cfg). α is not involved.

Number of runs: 3 training runs (1 per grid setting).

Output directories (OUTPUT_ROOT = output_sec4_1_1_spatial_grid):
  Each training run: <dataset>_s_dice_w0.1_S<NUM_PATCHES>/
    Example: output_sec4_1_1_spatial_grid/CUMT_Crack_s_dice_w0.1_S64/
  Summary report: sec4_1_1_CUMT_Crack_spatial_grid_dice_w0.1/

Usage (from the opensource root directory):
  python experiments/sec4_1_1_spatial_grid.py              # run all grids serially
  python experiments/sec4_1_1_spatial_grid.py 16           # run only NUM_PATCHES=16
  python experiments/sec4_1_1_spatial_grid.py 16 64 256    # run a subset (still serial)
  python experiments/sec4_1_1_spatial_grid.py --report     # no training; summarize existing results
Multi-GPU example:
  CUDA_VISIBLE_DEVICES=0 python experiments/sec4_1_1_spatial_grid.py 16 &
  CUDA_VISIBLE_DEVICES=1 python experiments/sec4_1_1_spatial_grid.py 64 &
  CUDA_VISIBLE_DEVICES=2 python experiments/sec4_1_1_spatial_grid.py 256 &
  wait
  python experiments/sec4_1_1_spatial_grid.py --report

Result summary:
  After all training finishes, make_report reads the test-set metrics of each run and writes
  ablation_table.csv (Precision / Recall / F1 / IoU; delta_* is the change relative to the first row 16(4x4))
  and ablation_metrics.svg (x-axis labels such as "16(4x4)") to the report directory.
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional, Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from cor_core.exp_runner import exp_dirname, make_report, resolve_output_root, run_grid

from experiments._protocol import (
    COR_WEIGHT,
    base_cfg,
    num_patches_grid_label,
)

# Main experimental dataset
DATASET_NAME = "CUMT_Crack"
# Main segmentation loss
LOSS_NAME = "dice"
# Spatial-redundancy-only model (U-Net + L_S), isolating the spatial branch
MODEL_NAME = "s"
# Spatial grid sizes to compare: 4×4 / 8×8 / 16×16
NUM_PATCHES_LIST = [16, 64, 256]
# Output root of this section (relative to the opensource root directory)
OUTPUT_ROOT = "output_sec4_1_1_spatial_grid"


def build_jobs(patches: Optional[Sequence[int]] = None):
    """Build the grid-sweep job list.

    Args:
        patches: NUM_PATCHES values to run; defaults to NUM_PATCHES_LIST.

    Returns:
        One job per NUM_PATCHES: label is a grid tag such as "16(4x4)",
        NUM_PATCHES overrides the grid size, and EXP_SUFFIX="_S<n>" separates the output directories.
    """
    values = list(NUM_PATCHES_LIST if patches is None else patches)
    return [
        {
            "label": num_patches_grid_label(n),
            "dataset": DATASET_NAME,
            "model": MODEL_NAME,
            "loss": LOSS_NAME,
            "NUM_PATCHES": n,
            "EXP_SUFFIX": f"_S{n}",
        }
        for n in values
    ]


def _parse_argv(argv: Optional[Sequence[str]] = None):
    """Parse the command line: --report and an optional list of NUM_PATCHES integers."""
    args = list(sys.argv[1:] if argv is None else argv)
    report_only = "--report" in args
    nums: List[int] = []
    for a in args:
        if a == "--report":
            continue
        try:
            n = int(a)
        except ValueError:
            print(f"[Error] Unknown argument: {a} (expected an integer NUM_PATCHES or --report)")
            sys.exit(1)
        if n not in NUM_PATCHES_LIST:
            print(f"[Error] NUM_PATCHES={n} is not in the allowed set {NUM_PATCHES_LIST}")
            sys.exit(1)
        nums.append(n)
    patches = nums if nums else None
    return report_only, patches


def main(argv: Optional[Sequence[str]] = None):
    """Train the specified (or all) grid settings and write the summary; exit with code 1 if no run succeeds.

    For multi-GPU runs, each process is given one NUM_PATCHES; run --report after all of them finish.
    """
    report_only, patches = _parse_argv(argv)
    jobs = build_jobs(patches)

    print("=" * 60)
    print("§4.1.1  Spatial grid NUM_PATCHES sweep (S branch)")
    print(f"  dataset={DATASET_NAME}  loss={LOSS_NAME}  w={COR_WEIGHT}")
    print(f"  patches={[j['NUM_PATCHES'] for j in jobs]}  report_only={report_only}")
    print("=" * 60)

    if report_only:
        out_root = resolve_output_root(OUTPUT_ROOT)
        runs = []
        for j in jobs:
            dname = exp_dirname(
                j["dataset"],
                j["model"],
                j["loss"],
                COR_WEIGHT,
                j.get("EXP_SUFFIX", ""),
            )
            ok = os.path.isfile(os.path.join(out_root, dname, "summary.txt"))
            print(f"  [{'OK' if ok else 'MISS'}] {dname}")
            if ok:
                runs.append(
                    {
                        "label": j["label"],
                        "dataset": j["dataset"],
                        "model": j["model"],
                        "loss": j["loss"],
                        "cor_weight": float(COR_WEIGHT),
                        "exp_suffix": j.get("EXP_SUFFIX", ""),
                        "exp_name": dname,
                        "out_features": None,
                    }
                )
        if not runs:
            print(f"[Error] No usable result directory (check {OUTPUT_ROOT})")
            sys.exit(1)
    else:
        runs = run_grid(jobs, base_cfg(OUTPUT_ROOT))
        if not runs:
            print(f"[Error] No successful experiment (check data/{DATASET_NAME})")
            sys.exit(1)

    # Do not write the full table when only a subset is trained, so incomplete results do not overwrite it;
    # write the report for --report or when the full set is run in one go.
    if report_only or patches is None:
        make_report(
            runs,
            OUTPUT_ROOT,
            f"sec4_1_1_{DATASET_NAME}_spatial_grid_{LOSS_NAME}_w{COR_WEIGHT}",
            title="§4.1.1 Spatial grid (NUM_PATCHES)",
            x_axis_name="NUM_PATCHES",
        )


if __name__ == "__main__":
    main()
