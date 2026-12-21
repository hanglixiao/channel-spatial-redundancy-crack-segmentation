# -*- coding: utf-8 -*-
"""
Ablation comparison report
==========================

Responsibilities of this module:
  Aggregate the test-set average metrics of each model and write:
    - ablation_table.csv    statistics table (including the change relative to base)
    - ablation_metrics.svg  line chart: x-axis = method, y-axis = 0~1, four metric lines
  Used to generate the result comparison tables of the subsections of Chapter 4 of the paper
  (ablation, loss compatibility, architectures, datasets, comparison methods).

Main public functions:
  - generate_comparison_report : generic comparison report; input [(label, experiment directory), ...] (used by exp_runner.make_report)
  - generate_ablation_report   : builds directory names from "dataset + model list + loss + w" to generate an ablation report
  - collect_rows_from_dirs / collect_ablation_rows : collect metric rows from experiment directories
  - write_ablation_table       : write the CSV table
  - plot_ablation_metrics      : draw the line chart on its own

Call graph:
  - exp_runner.make_report → generate_comparison_report;
  - experiments/_protocol.py reuses _parse_summary to read best_val_iou for α selection;
  - the metrics come from evaluation_metrics.txt written by evaluate.evaluate_predictions
    (averages of the per-image test-set metrics, 4 decimal places), and from summary.txt written by
    experiment.ExperimentRun.save_summary.

Output files:
  <report_dir>/ablation_table.csv (UTF-8 with BOM, can be opened directly in Excel), columns:
    model            method label (row order follows the input order; row 1 is the reference)
    precision / recall / f1 / iou            test-set average metrics, 4 decimal places; empty if missing
    delta_precision / delta_recall / delta_f1 / delta_iou
                     difference of the current row minus row 1, signed, 4 decimal places; empty for row 1
  <report_dir>/ablation_metrics.svg: four metric polylines, y-axis fixed to [0, 1].
"""
from __future__ import annotations

import csv
import os
import re
from io import StringIO
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

# Use a non-interactive backend in headless environments (servers); files are only saved
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# The four metrics in the report (corresponding to the averages in evaluation_metrics.txt)
METRIC_KEYS = ("precision", "recall", "f1", "iou")
METRIC_LABELS = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "iou": "IoU",
}


def _parse_eval_file(path: str) -> Optional[Dict[str, float]]:
    """
    Parse the final averages from evaluation_metrics.txt.

    Relies on the output format of evaluate.evaluate_predictions:
        Average:
           Precision: 0.xxxx    Recall: 0.xxxx    F1 Score: 0.xxxx    IOU: 0.xxxx
    First find all "Average:" blocks (up to an empty line or the end of the file) and take the last one;
    if none is found, match directly with a looser regular expression.

    Args:
        path (str): path of evaluation_metrics.txt.

    Returns:
        dict[str, float] | None: {"precision", "recall", "f1", "iou"}, i.e. the test-set average metrics;
        None if the file does not exist or parsing fails.
    """
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # Take the last "Average" block
    # The escaped alternative also accepts evaluation files produced by the Chinese version of the code
    blocks = list(re.finditer(r"(?:Average|\u5e73\u5747\u503c):\s*\n(.*?)(?:\n\s*\n|\Z)", text, re.S))
    if not blocks:
        # Fallback for files without a trailing empty line
        m = re.search(
            r"(?:Average|\u5e73\u5747\u503c):\s*\n\s*Precision:\s*([\d.]+)\s+"
            r"Recall:\s*([\d.]+)\s+"
            r"F1 Score:\s*([\d.]+)\s+"
            r"IOU:\s*([\d.]+)",
            text,
            re.I,
        )
        if not m:
            return None
        return {
            "precision": float(m.group(1)),
            "recall": float(m.group(2)),
            "f1": float(m.group(3)),
            "iou": float(m.group(4)),
        }

    tail = blocks[-1].group(1)
    m = re.search(
        r"Precision:\s*([\d.]+).*?Recall:\s*([\d.]+).*?"
        r"F1 Score:\s*([\d.]+).*?IOU:\s*([\d.]+)",
        tail,
        re.I | re.S,
    )
    if not m:
        return None
    return {
        "precision": float(m.group(1)),
        "recall": float(m.group(2)),
        "f1": float(m.group(3)),
        "iou": float(m.group(4)),
    }


def _parse_summary(path: str) -> Dict[str, Any]:
    """
    Read best_val_iou / train_duration etc. from summary.txt.

    Parses line by line as "key: value" (split at the first colon only) and keeps only the four keys
    best_val_iou, best_epoch, train_duration and train_duration_sec.

    Args:
        path (str): path of summary.txt.

    Returns:
        dict[str, str]: the above keys → string values (no type conversion); an empty dict if the file does not exist.
    """
    out: Dict[str, Any] = {}
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k, v = k.strip(), v.strip()
            if k in ("best_val_iou", "best_epoch", "train_duration", "train_duration_sec"):
                out[k] = v
    return out


def collect_ablation_rows(
    output_root: str,
    dataset: str,
    models: List[str],
    loss_name: str,
    cor_weight: float,
) -> List[Dict[str, Any]]:
    """
    Collect one row of metrics per model, in model order.

    Experiment directories are built as <output_root>/<dataset>_<model>_<loss_name>_w<cor_weight>,
    without EXP_SUFFIX, so this is not applicable to CS directories with an α suffix (in that case use
    collect_rows_from_dirs and give the directories explicitly).

    Args:
        output_root (str): experiment output root directory.
        dataset (str): dataset directory name.
        models (list[str]): list of MODEL_NAMEs, the first usually being base.
        loss_name (str): LOSS_NAME.
        cor_weight (float): redundancy weight w (used to build the directory name).

    Returns:
        list[dict]: one row per model, with fields: model, exp_dir, precision, recall, f1, iou
        (test-set metrics, None if missing), best_val_iou, train_duration (from summary.txt, string or None).
    """
    rows = []
    for name in models:
        exp = f"{dataset}_{name}_{loss_name}_w{cor_weight}"
        exp_dir = os.path.join(output_root, exp)
        metrics = _parse_eval_file(os.path.join(exp_dir, "evaluation_metrics.txt"))
        summary = _parse_summary(os.path.join(exp_dir, "summary.txt"))
        row: Dict[str, Any] = {
            "model": name,
            "exp_dir": exp_dir,
            "precision": None,
            "recall": None,
            "f1": None,
            "iou": None,
        }
        if metrics:
            row.update(metrics)
        row["best_val_iou"] = summary.get("best_val_iou")
        row["train_duration"] = summary.get("train_duration")
        rows.append(row)
    return rows


def _fmt_num(v: Optional[float]) -> str:
    """Format a number as a string with 4 decimal places; None → empty string."""
    if v is None:
        return ""
    return f"{v:.4f}"


def _delta_num(cur: Optional[float], base: Optional[float]) -> str:
    """Difference cur − base, signed, 4 decimal places; empty string if either is None."""
    if cur is None or base is None:
        return ""
    return f"{cur - base:+.4f}"


def write_ablation_table(rows: List[Dict[str, Any]], out_path: str) -> str:
    """
    Write the CSV statistics table: absolute metrics of each method + change relative to base.
    Return the table text (also printed).

    The reference is rows[0] (the first row), delta_x = row[x] − rows[0][x].
    This function only returns the text; printing is done by the caller (generate_comparison_report).

    Args:
        rows (list[dict]): metric rows, must contain model / precision / recall / f1 / iou.
        out_path (str): CSV output path; written as UTF-8 with BOM, the parent directory is created automatically.

    Returns:
        str: CSV text (without BOM).
    """
    base = rows[0] if rows else None
    fieldnames = [
        "model",
        "precision",
        "recall",
        "f1",
        "iou",
        "delta_precision",
        "delta_recall",
        "delta_f1",
        "delta_iou",
    ]

    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()

    # The four metrics of the reference row (first row)
    bp = base.get("precision") if base else None
    br = base.get("recall") if base else None
    bf = base.get("f1") if base else None
    bi = base.get("iou") if base else None

    for i, row in enumerate(rows):
        is_base = i == 0
        writer.writerow(
            {
                "model": row["model"],
                "precision": _fmt_num(row.get("precision")),
                "recall": _fmt_num(row.get("recall")),
                "f1": _fmt_num(row.get("f1")),
                "iou": _fmt_num(row.get("iou")),
                "delta_precision": "" if is_base else _delta_num(row.get("precision"), bp),
                "delta_recall": "" if is_base else _delta_num(row.get("recall"), br),
                "delta_f1": "" if is_base else _delta_num(row.get("f1"), bf),
                "delta_iou": "" if is_base else _delta_num(row.get("iou"), bi),
            }
        )

    text = buf.getvalue()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    # utf-8-sig writes a BOM so that Excel correctly recognizes non-ASCII (e.g. Chinese) text
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        f.write(text)
    return text


def plot_ablation_metrics(rows: List[Dict[str, Any]], out_path: str) -> None:
    """
    Line chart: x-axis = different methods, y-axis = 0~1, four metric curves.

    The title is fixed to "Ablation: Test Metrics by Method"; a metric missing in all rows is not drawn.
    generate_comparison_report contains its own copy of similar plotting code with a customizable
    title / x-axis name and does not call this function.

    Args:
        rows (list[dict]): metric rows, must contain model and the keys in METRIC_KEYS (values may be None).
        out_path (str): output path of the SVG (or any other format supported by matplotlib); the parent
            directory is created automatically.
    """
    models = [r["model"] for r in rows]
    x = list(range(len(models)))

    fig, ax = plt.subplots(figsize=(8, 5))
    markers = {"precision": "o", "recall": "s", "f1": "^", "iou": "D"}
    for key in METRIC_KEYS:
        ys = [r.get(key) for r in rows]
        # If metrics are missing, the None points are skipped in the polyline
        if all(v is None for v in ys):
            continue
        ax.plot(
            x,
            ys,
            marker=markers[key],
            linewidth=2,
            markersize=8,
            label=METRIC_LABELS[key],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_xlabel("Method")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Ablation: Test Metrics by Method")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best")
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def collect_rows_from_dirs(
    entries: List[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    """
    entries: [(label, exp_dir), ...]
    Collect metrics from evaluation_metrics.txt in each experiment directory.

    Args:
        entries (list[tuple[str, str]]): list of (method label, experiment directory); the order is the table row order.

    Returns:
        list[dict]: one row per item, with fields: model (i.e. label), exp_dir, precision, recall, f1, iou
        (test-set average metrics, None if missing), best_val_iou, train_duration (from summary.txt, string or None).
    """
    rows = []
    for label, exp_dir in entries:
        metrics = _parse_eval_file(os.path.join(exp_dir, "evaluation_metrics.txt"))
        summary = _parse_summary(os.path.join(exp_dir, "summary.txt"))
        row: Dict[str, Any] = {
            "model": label,
            "exp_dir": exp_dir,
            "precision": None,
            "recall": None,
            "f1": None,
            "iou": None,
        }
        if metrics:
            row.update(metrics)
        row["best_val_iou"] = summary.get("best_val_iou")
        row["train_duration"] = summary.get("train_duration")
        rows.append(row)
    return rows


def generate_comparison_report(
    entries: List[Tuple[str, str]],
    report_dir: str,
    *,
    title: str = "Experiment Metrics",
    x_axis_name: str = "Method",
    table_name: str = "ablation_table.csv",
    fig_name: str = "ablation_metrics.svg",
) -> str:
    """
    Generic comparison report: CSV statistics table + line chart (x-axis = label, y-axis = 0~1, four metrics).
    Δ is computed relative to the first row.

    Args:
        entries (list[tuple[str, str]]): list of (label, exp_dir); the first item is the reference for the
            differences (usually Baseline). Directories without evaluation_metrics.txt get empty metrics.
        report_dir (str): report output directory (created automatically).
        title (str): default "Experiment Metrics", title of the line chart.
        x_axis_name (str): default "Method", x-axis name of the line chart.
        table_name (str): default "ablation_table.csv", CSV file name.
        fig_name (str): default "ablation_metrics.svg", file name of the line chart.

    Returns:
        str: report_dir. The CSV text and the paths of the two output files are also printed to the console.
    """
    os.makedirs(report_dir, exist_ok=True)
    rows = collect_rows_from_dirs(entries)
    table_path = os.path.join(report_dir, table_name)
    fig_path = os.path.join(report_dir, fig_name)

    text = write_ablation_table(rows, table_path)
    models = [r["model"] for r in rows]
    x = list(range(len(models)))
    # Figure width grows with the number of methods, at least 8 inches
    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.2), 5))
    markers = {"precision": "o", "recall": "s", "f1": "^", "iou": "D"}
    for key in METRIC_KEYS:
        ys = [r.get(key) for r in rows]
        if all(v is None for v in ys):
            continue
        ax.plot(
            x, ys, marker=markers[key], linewidth=2, markersize=8, label=METRIC_LABELS[key]
        )
    ax.set_xticks(x)
    # Rotate x-axis labels by 15° when there are more than 5 methods, to avoid overlap
    ax.set_xticklabels(models, rotation=15 if len(models) > 5 else 0)
    ax.set_xlabel(x_axis_name)
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)

    print(text)
    print(f"Table: {table_path}")
    print(f"Figure: {fig_path}")
    return report_dir


def generate_ablation_report(
    output_root: str,
    dataset: str,
    models: List[str],
    loss_name: str,
    cor_weight: float,
    report_dir: Optional[str] = None,
) -> str:
    """
    Generate the ablation statistics table + metric line chart.
    Return the report directory path.

    Experiment directories are built as <output_root>/<dataset>_<model>_<loss_name>_w<cor_weight> (without EXP_SUFFIX);
    the x-axis labels are the model names; the title is fixed to "Ablation: Test Metrics by Method".

    Args:
        output_root (str): experiment output root directory.
        dataset (str): dataset directory name.
        models (list[str]): list of MODEL_NAMEs; the first one is the reference for the differences (e.g. ["base", "c", "s", "cs"]).
        loss_name (str): LOSS_NAME.
        cor_weight (float): redundancy weight w (used to build the directory name).
        report_dir (str | None): default None, uses <output_root>/<dataset>_ablation_<loss_name>_w<cor_weight>.

    Returns:
        str: report directory path.
    """
    if report_dir is None:
        report_dir = os.path.join(
            output_root, f"{dataset}_ablation_{loss_name}_w{cor_weight}"
        )
    entries = [
        (
            name,
            os.path.join(
                output_root, f"{dataset}_{name}_{loss_name}_w{cor_weight}"
            ),
        )
        for name in models
    ]
    return generate_comparison_report(
        entries,
        report_dir,
        title="Ablation: Test Metrics by Method",
        x_axis_name="Method",
    )
