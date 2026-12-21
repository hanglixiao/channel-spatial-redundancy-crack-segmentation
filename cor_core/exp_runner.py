# -*- coding: utf-8 -*-
"""
Shared utilities for batch experiments
======================================

Responsibilities of this module:
  Shared by experiments/sec4_*.py: write the configuration into the global variables of run_train,
  run a group of (dataset, model, loss) jobs in sequence, and aggregate a comparison report.
  Jobs whose data directory does not exist are skipped automatically.
  Corresponds to the batch scheduling of the experiments in the subsections of Chapter 4 of the paper
  (4.1.1, 4.1.2, 4.3.1–4.3.4, 4.4.1, 4.4.2).

Main public functions:
  - run_grid             : run a group of jobs in sequence and return the metadata list of completed experiments
  - run_one              : override the configuration and call run_train.main() to complete one training + prediction + evaluation
  - make_report          : generate a CSV comparison table and a line chart from a run list
  - exp_dirname          : naming rule of experiment directories
  - merge_job_cfg / apply_base_settings : configuration merging and writing
  - resolve_output_root / data_dir_ready / model_ready : path resolution and precondition checks

Call graph:
  experiments/sec4_*.py
    → _protocol.base_cfg() builds the shared configuration (the paper's unified protocol: w=0.1, Adam lr=1e-3, batch 8,
      200 epochs, seed 42, etc.), _protocol.cs_alpha_jobs() generates the α sweep jobs
    → run_grid(jobs, base_cfg) → run_one → apply_base_settings (setattr on the run_train module)
      → run_train.main()
    → make_report(runs, ...) → ablation_report.generate_comparison_report

Job dict convention (elements of jobs in run_grid):
  Required  label    x-axis name in the report, e.g. "CS|α=0.6"
            dataset  dataset directory name under data/, e.g. "CUMT_Crack"
            model    MODEL_NAME, must be registered in cor_core.models.MODEL_REGISTRY
            loss     LOSS_NAME, e.g. "dice"
  Optional  out_features  number of output classes (multi-class tasks)
            overrides     dict, any _RT_KEYS overrides
            any _RT_KEYS key written directly at the top level of the job (e.g. COR_CS_FUSE_ALPHA, EXP_SUFFIX, NUM_PATCHES)

Note: apply_base_settings modifies the global variables of the run_train module directly; values written by
the previous job persist into the next job unless the next cfg also contains that key; run_grid always merges
on top of the complete base_cfg, so in normal use jobs do not affect each other.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# opensource root directory (this file is located at <root>/cor_core/); added to sys.path so that run_train can be imported
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import run_train as rt
from cor_core.ablation_report import generate_comparison_report
from cor_core.models import MODEL_REGISTRY, list_available_models


# Configuration keys of run_train that may be overridden (meanings: see the configuration section of run_train.py)
_RT_KEYS = (
    "DATASET_NAME",
    "DATA_ROOT",
    "MODEL_NAME",
    "LOSS_NAME",
    "COR_WEIGHT",
    "IN_FEATURES",
    "OUT_FEATURES",
    "COLOR_MAP_FILE",
    "INIT_FEATURES",
    "BACKBONE_EXTRA",    # Section 4.3.2 architecture hyperparameter dict
    "ENH_EXTRA",         # Section 4.4 module enhancement hyperparameter dict
    "DROPOUT_PROB",
    "FCLOSS_FACTOR",     # Section 4.4 FC-Loss scaling factor r
    "SCD_SAMPLE_RATIO",  # Section 4.4 SCD channel sampling ratio
    "NUM_PATCHES",       # total number of grid cells of the spatial branch
    "CHANNEL_POOL",      # pooling side length of the channel branch
    "SPATIAL_MIN_DIST",  # minimum Chebyshev distance of grid-cell pairs in the spatial branch
    "COR_CS_FUSE_ALPHA", # CS fusion coefficient α
    "BATCH_SIZE",
    "NUM_EPOCHS",
    "PATIENCE",
    "LR",
    "NUM_WORKERS",
    "RANDOM_SEED",
    "USE_CUDA",
    "OUTPUT_ROOT",
    "EXP_SUFFIX",        # experiment directory suffix, e.g. _S64
    "RUN_PREDICT",
    "RUN_EVAL",
)

# Job metadata keys (not written to run_train directly)
_JOB_META_KEYS = frozenset(
    {"label", "dataset", "model", "loss", "out_features", "overrides"}
)


def resolve_output_root(output_root: str) -> str:
    """
    Resolve the output root directory to an absolute path.

    Args:
        output_root (str): absolute paths are returned as is; relative paths are resolved relative to the
            opensource root directory (_ROOT), consistent with the rule of run_train.resolve.

    Returns:
        str: the normalized absolute path.
    """
    if os.path.isabs(output_root):
        return output_root
    return os.path.normpath(os.path.join(_ROOT, output_root))


def apply_base_settings(cfg: Dict[str, Any]) -> None:
    """
    Override the global configuration of run_train with cfg (only known keys are written).

    Args:
        cfg (dict[str, Any]): configuration dict whose keys are global variable names of the run_train
            configuration section (see _RT_KEYS); keys not in _RT_KEYS are ignored, and keys missing from cfg
            keep the current value in run_train.
    """
    for k in _RT_KEYS:
        if k in cfg:
            setattr(rt, k, cfg[k])


def exp_dirname(
    dataset: str,
    model: str,
    loss: str,
    cor_weight: float,
    exp_suffix: str = "",
) -> str:
    """
    Experiment directory name; must stay consistent with how exp_name is built in run_train.main().

    Format: <dataset>_<model>_<loss>_w<cor_weight><exp_suffix>
    Example: exp_dirname("CUMT_Crack", "cs", "dice", 0.1, "_a0p6") → "CUMT_Crack_cs_dice_w0.1_a0p6"

    Args:
        dataset (str): dataset directory name.
        model (str): MODEL_NAME.
        loss (str): LOSS_NAME.
        cor_weight (float): redundancy weight w, written in Python's default format (0.1 → "0.1").
        exp_suffix (str): default "". Directory suffix; the CS α sweep uses "_a0p3".."_a0p7".

    Returns:
        str: directory name (without OUTPUT_ROOT).
    """
    return f"{dataset}_{model}_{loss}_w{cor_weight}{exp_suffix}"


def data_dir_ready(data_root: str, dataset: str) -> bool:
    """
    Check whether the training image directory of the dataset exists.

    Args:
        data_root (str): data root directory; relative paths are resolved relative to the opensource root directory.
        dataset (str): dataset directory name.

    Returns:
        bool: True if <data_root>/<dataset>/train/images exists (val / test are not checked).
    """
    root = data_root if os.path.isabs(data_root) else os.path.join(_ROOT, data_root)
    train = os.path.join(root, dataset, "train", "images")
    return os.path.isdir(train)


def model_ready(model_name: str) -> bool:
    """
    Whether the model name (lower-cased and stripped of whitespace) is registered in cor_core.models.MODEL_REGISTRY.

    Args:
        model_name (str): MODEL_NAME.

    Returns:
        bool: True if registered.
    """
    return model_name.lower().strip() in MODEL_REGISTRY


def merge_job_cfg(base_cfg: Dict[str, Any], job: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge base_cfg with the job-level overrides (overrides + _RT_KEYS written directly).

    Priority (low → high): base_cfg < job["overrides"] < _RT_KEYS keys at the top level of the job.
    The job's metadata keys (_JOB_META_KEYS) and unknown keys do not enter the result.

    Args:
        base_cfg (dict[str, Any]): shared configuration (usually from _protocol.base_cfg).
        job (dict[str, Any]): a single job dict.

    Returns:
        dict[str, Any]: a new configuration dict (base_cfg is not modified).
    """
    cfg = dict(base_cfg)
    overrides = job.get("overrides") or {}
    cfg.update(overrides)
    for k, v in job.items():
        if k in _JOB_META_KEYS:
            continue
        if k in _RT_KEYS:
            cfg[k] = v
    return cfg


def run_one(
    *,
    dataset: str,
    model: str,
    loss: str,
    base_cfg: Dict[str, Any],
    out_features: Optional[int] = None,
) -> str:
    """
    Run a single training. Return the experiment directory name (relative to OUTPUT_ROOT).

    Steps: override base_cfg with dataset / model / loss (and out_features) → write into the run_train
    global variables → call run_train.main() (training, saving the best weights by validation-set IoU,
    test-set prediction and evaluation, writing summary.txt).

    Args:
        dataset (str): dataset directory name, written to DATASET_NAME.
        model (str): written to MODEL_NAME.
        loss (str): written to LOSS_NAME.
        base_cfg (dict[str, Any]): the already merged configuration (in run_grid, the result of merge_job_cfg).
        out_features (int | None): default None, OUT_FEATURES is not overridden; otherwise written to OUT_FEATURES.

    Returns:
        str: exp_dirname(dataset, model, loss, float(COR_WEIGHT), EXP_SUFFIX).
    """
    cfg = dict(base_cfg)
    cfg["DATASET_NAME"] = dataset
    cfg["MODEL_NAME"] = model
    cfg["LOSS_NAME"] = loss
    if out_features is not None:
        cfg["OUT_FEATURES"] = out_features
    apply_base_settings(cfg)

    suffix = str(cfg.get("EXP_SUFFIX", "") or "")
    print(
        f"\n######## train  dataset={dataset}  model={model}  "
        f"loss={loss}  out={cfg.get('OUT_FEATURES', rt.OUT_FEATURES)}"
        f"{f'  suffix={suffix}' if suffix else ''} ########\n"
    )
    rt.main()
    return exp_dirname(
        dataset,
        model,
        loss,
        float(cfg.get("COR_WEIGHT", rt.COR_WEIGHT)),
        suffix,
    )


def run_grid(
    jobs: Sequence[Dict[str, Any]],
    base_cfg: Dict[str, Any],
    *,
    skip_missing_data: bool = True,
    skip_missing_model: bool = True,
) -> List[Dict[str, Any]]:
    """
    Each item of jobs contains at least: label, dataset, model, loss;
    optionally out_features / overrides / any _RT_KEYS (e.g. NUM_PATCHES, EXP_SUFFIX).
    Return the metadata list of runs that were actually completed (or whose existing results can be aggregated).

    Jobs are executed serially in the order of jobs; every job is retrained (it is not checked whether
    the output directory already has results; files in a directory of the same name are overwritten).

    Args:
        jobs (Sequence[dict]): job list; field conventions are described in the module docstring.
        base_cfg (dict[str, Any]): shared configuration; each job is merged on top of it with merge_job_cfg.
        skip_missing_data (bool): default True; skip the job if <DATA_ROOT>/<dataset>/train/images does not exist.
        skip_missing_model (bool): default True; skip the job if the model is not registered in MODEL_REGISTRY.

    Returns:
        list[dict]: one item per executed job, with fields:
            label, dataset, model, loss,
            cor_weight (float, default 0.1), exp_suffix (str),
            exp_name (experiment directory name), out_features (may be None).
        Can be passed directly to make_report.
    """
    done: List[Dict[str, Any]] = []
    data_root = base_cfg.get("DATA_ROOT", "data")
    for job in jobs:
        label = job["label"]
        dataset = job["dataset"]
        model = job["model"]
        loss = job["loss"]
        out_features = job.get("out_features")
        cfg = merge_job_cfg(base_cfg, job)
        data_root_job = cfg.get("DATA_ROOT", data_root)

        if skip_missing_data and not data_dir_ready(data_root_job, dataset):
            print(f"[Skip] Data not found: {data_root_job}/{dataset}  ({label})")
            continue
        if skip_missing_model and not model_ready(model):
            print(
                f"[Skip] Model not registered: {model}  ({label}); "
                f"available={list_available_models()}"
            )
            continue

        exp_name = run_one(
            dataset=dataset,
            model=model,
            loss=loss,
            base_cfg=cfg,
            out_features=out_features,
        )
        done.append(
            {
                "label": label,
                "dataset": dataset,
                "model": model,
                "loss": loss,
                "cor_weight": float(cfg.get("COR_WEIGHT", 0.1)),
                "exp_suffix": str(cfg.get("EXP_SUFFIX", "") or ""),
                "exp_name": exp_name,
                "out_features": out_features,
            }
        )
    return done


def make_report(
    runs: Iterable[Dict[str, Any]],
    output_root: str,
    report_name: str,
    *,
    title: str = "Experiment Metrics",
    x_axis_name: str = "Method",
) -> str:
    """
    runs: contain label + exp_name (or dataset/model/loss/cor_weight[/exp_suffix]).
    The x-axis uses label; the y-axis shows the four metrics in 0~1.

    Reads evaluation_metrics.txt (test-set average metrics) and summary.txt from each experiment directory,
    writes ablation_table.csv and ablation_metrics.svg under <output_root>/<report_name>/,
    and computes the differences of each metric relative to the first item of runs as the reference
    (see ablation_report.generate_comparison_report for details).

    Args:
        runs (Iterable[dict]): usually the return value of run_grid; exp_name is used directly if present,
            otherwise the directory name is built with exp_dirname from dataset / model / loss / cor_weight / exp_suffix.
        output_root (str): experiment output root directory (relative paths are relative to the opensource root directory).
        report_name (str): name of the report subdirectory.
        title (str): default "Experiment Metrics", title of the line chart.
        x_axis_name (str): default "Method", x-axis name of the line chart.

    Returns:
        str: absolute path of the report directory.
    """
    out_root = resolve_output_root(output_root)
    report_dir = os.path.join(out_root, report_name)
    entries: List[Tuple[str, str]] = []
    for r in runs:
        label = r["label"]
        if "exp_name" in r:
            exp_dir = os.path.join(out_root, r["exp_name"])
        else:
            exp_dir = os.path.join(
                out_root,
                exp_dirname(
                    r["dataset"],
                    r["model"],
                    r["loss"],
                    r["cor_weight"],
                    r.get("exp_suffix", ""),
                ),
            )
        entries.append((label, exp_dir))

    return generate_comparison_report(
        entries,
        report_dir,
        title=title,
        x_axis_name=x_axis_name,
    )
