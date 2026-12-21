# -*- coding: utf-8 -*-
"""
Baseline training loop (train_base)
========================

Segmentation loss only; c/s of every stage are still logged. Results are written to the ExperimentRun directory structure.
Returns a summary dict including the training duration.

Applies to models with use_cor_loss=False in the registry: U-Net Baseline, *_base of each architecture in 4.3.2,
and the 4.4.1 module enhancement methods. Differences from train_cor:
    - the loss is L_seg only;
    - in training mode the model returns an 11-tuple (out, c1..c5, s1..s5), without scores;
    - validation runs the forward pass with inference=True, without computing redundancy.
The model selection rule and the way curves and history are saved are the same as in train_cor.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from cor_core.experiment import ExperimentRun, format_duration
from cor_core.metrics import segmentation_metrics


def train_and_validate(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_fn,
    num_epochs,
    patience,
    exp: ExperimentRun,
    train_on_gpu=False,
) -> Dict[str, Any]:
    """
    Args:
        model: model that returns (out, c1..c5, s1..s5) in training mode.
        train_loader / val_loader: each batch is a dict, "image" [B, C, H, W], "label" [B, K, H, W].
        optimizer: optimiser (Adam in this work, lr = 1e-3).
        loss_fn: segmentation loss L_seg.
        num_epochs: number of training epochs.
        patience: the best weights are selected by validation-set IoU only within the last patience epochs; this is not early stopping.
        exp: ExperimentRun, provides the save paths.
        train_on_gpu: if True, the data are moved to the GPU.

    Returns:
        summary dict, with fields as in train_cor (without cor_weight).
    """
    # Metric sequences with one value per epoch
    train_losses, val_losses = [], []
    train_ious, train_recalls, train_f1_scores, train_precisions = [], [], [], []
    val_ious, val_recalls, val_f1_scores, val_precisions = [], [], [], []

    # Per-epoch mean redundancy of each stage, only logged and not optimised
    train_c1_values, train_c2_values, train_c3_values = [], [], []
    train_c4_values, train_c5_values = [], []
    train_s1_values, train_s2_values, train_s3_values = [], [], []
    train_s4_values, train_s5_values = [], []

    best_iou = 0.0
    best_epoch = 0
    best_val_precision = best_val_recall = best_val_f1 = 0.0

    start_time = time.time()

    for epoch in range(num_epochs):
        # ---------------- Training phase ----------------
        model.train()
        train_loss_sum = 0.0
        train_precision_sum = train_recall_sum = train_f1_sum = train_iou_sum = 0.0
        train_c1_sum = train_c2_sum = train_c3_sum = train_c4_sum = train_c5_sum = 0.0
        train_s1_sum = train_s2_sum = train_s3_sum = train_s4_sum = train_s5_sum = 0.0

        with tqdm(
            total=len(train_loader),
            desc=f"Epoch [{epoch + 1}/{num_epochs}] (Train)",
        ) as pbar:
            for i_batch, sample_batched in enumerate(train_loader):
                images_batch = sample_batched["image"]
                target_labels = sample_batched["label"]
                if train_on_gpu:
                    images_batch = images_batch.cuda()
                    target_labels = target_labels.cuda()

                optimizer.zero_grad()
                output_tuple = model(images_batch)
                m_label_out_ = output_tuple[0]   # [B, K, H, W] probability map
                c1, c2, c3, c4, c5, s1, s2, s3, s4, s5 = output_tuple[1:]

                # Backpropagate the segmentation loss only; c/s are only logged via .item()
                train_loss = loss_fn(m_label_out_, target_labels.float())
                train_loss.backward()
                optimizer.step()

                p, r, f1, iou = segmentation_metrics(
                    m_label_out_.detach().cpu().numpy(),
                    target_labels.detach().cpu().numpy(),
                )

                train_loss_sum += train_loss.item()
                train_precision_sum += p
                train_recall_sum += r
                train_f1_sum += f1
                train_iou_sum += iou
                train_c1_sum += c1.item()
                train_c2_sum += c2.item()
                train_c3_sum += c3.item()
                train_c4_sum += c4.item()
                train_c5_sum += c5.item()
                train_s1_sum += s1.item()
                train_s2_sum += s2.item()
                train_s3_sum += s3.item()
                train_s4_sum += s4.item()
                train_s5_sum += s5.item()

                pbar.update(1)
                n = i_batch + 1
                pbar.set_postfix(
                    {
                        "Loss": f"{train_loss_sum / n:.4f}",
                        "IoU": f"{train_iou_sum / n:.4f}",
                        "F1": f"{train_f1_sum / n:.4f}",
                    }
                )

        n_train = len(train_loader)
        train_losses.append(train_loss_sum / n_train)
        train_precisions.append(train_precision_sum / n_train)
        train_recalls.append(train_recall_sum / n_train)
        train_f1_scores.append(train_f1_sum / n_train)
        train_ious.append(train_iou_sum / n_train)
        train_c1_values.append(train_c1_sum / n_train)
        train_c2_values.append(train_c2_sum / n_train)
        train_c3_values.append(train_c3_sum / n_train)
        train_c4_values.append(train_c4_sum / n_train)
        train_c5_values.append(train_c5_sum / n_train)
        train_s1_values.append(train_s1_sum / n_train)
        train_s2_values.append(train_s2_sum / n_train)
        train_s3_values.append(train_s3_sum / n_train)
        train_s4_values.append(train_s4_sum / n_train)
        train_s5_values.append(train_s5_sum / n_train)

        # ---------------- Validation phase ----------------
        model.eval()
        val_loss_sum = val_precision_sum = val_recall_sum = 0.0
        val_f1_sum = val_iou_sum = 0.0

        with torch.no_grad():
            with tqdm(
                total=len(val_loader),
                desc=f"Epoch [{epoch + 1}/{num_epochs}] (Val)",
                dynamic_ncols=True,
            ) as pbar:
                for i_batch, sample_batched in enumerate(val_loader):
                    images_batch = sample_batched["image"]
                    target_labels = sample_batched["label"]
                    if train_on_gpu:
                        images_batch = images_batch.cuda()
                        target_labels = target_labels.cuda()

                    m_label_out_ = model(images_batch, inference=True)
                    val_loss = loss_fn(m_label_out_, target_labels.float())

                    p, r, f1, iou = segmentation_metrics(
                        m_label_out_.detach().cpu().numpy(),
                        target_labels.detach().cpu().numpy(),
                    )

                    val_loss_sum += val_loss.item()
                    val_precision_sum += p
                    val_recall_sum += r
                    val_f1_sum += f1
                    val_iou_sum += iou
                    pbar.update(1)
                    n = i_batch + 1
                    pbar.set_postfix(
                        {
                            "Loss": f"{val_loss_sum / n:.4f}",
                            "IoU": f"{val_iou_sum / n:.4f}",
                            "F1": f"{val_f1_sum / n:.4f}",
                        }
                    )

        n_val = len(val_loader)
        val_loss_avg = val_loss_sum / n_val
        val_iou_avg = val_iou_sum / n_val
        val_losses.append(val_loss_avg)
        val_ious.append(val_iou_avg)
        val_recalls.append(val_recall_sum / n_val)
        val_f1_scores.append(val_f1_sum / n_val)
        val_precisions.append(val_precision_sum / n_val)

        # Model selection: within the last patience epochs, the saved weights are overwritten whenever the validation-set IoU reaches a new best
        if epoch >= num_epochs - patience and val_iou_avg > best_iou:
            best_iou = float(val_iou_avg)
            best_epoch = epoch + 1
            best_val_precision = float(val_precision_sum / n_val)
            best_val_recall = float(val_recall_sum / n_val)
            best_val_f1 = float(val_f1_sum / n_val)
            torch.save(model.state_dict(), exp.best_model_path)

    # ---------------- End of training: save curves and history ----------------
    duration_sec = time.time() - start_time
    duration_str = format_duration(duration_sec)
    print(f"Total training time: {duration_str} ({duration_sec:.2f}s)")
    print(f"Best model: epoch={best_epoch}, Val IoU={best_iou:.4f}")
    print(f"Weights path: {exp.best_model_path}")

    def _save_curve(y_train, y_val, ylabel, title, filename):
        """Plot the training / validation curves in one figure with the y-axis fixed to [0, 1] and save to fig_dir/filename."""
        fig = plt.figure(figsize=(10, 5))
        plt.plot(y_train, label=f"Train {ylabel}")
        plt.plot(y_val, label=f"Val {ylabel}")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.ylim(0, 1)
        plt.legend()
        plt.grid(True)
        fig.savefig(os.path.join(exp.fig_dir, filename))
        plt.close(fig)

    _save_curve(train_losses, val_losses, "Loss", "Train vs Val Loss", "loss_curve.svg")
    _save_curve(train_ious, val_ious, "IoU", "Train vs Val IoU", "iou_curve.svg")
    _save_curve(train_f1_scores, val_f1_scores, "F1", "Train vs Val F1", "f1_curve.svg")
    _save_curve(train_recalls, val_recalls, "Recall", "Train vs Val Recall", "recall_curve.svg")
    _save_curve(
        train_precisions, val_precisions, "Precision",
        "Train vs Val Precision", "precision_curve.svg",
    )

    # 2×5 subplots: top row C1..C5, bottom row S1..S5 (per-epoch means on the training set)
    fig = plt.figure(figsize=(20, 8))
    cor_labels = ["C1", "C2", "C3", "C4", "C5", "S1", "S2", "S3", "S4", "S5"]
    all_cor = [
        train_c1_values, train_c2_values, train_c3_values,
        train_c4_values, train_c5_values,
        train_s1_values, train_s2_values, train_s3_values,
        train_s4_values, train_s5_values,
    ]
    for i, name in enumerate(cor_labels):
        ax = plt.subplot(2, 5, i + 1)
        ax.plot(all_cor[i])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.set_ylim(0, 1)
        ax.set_title(f"{name} (Train)")
        ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(exp.fig_dir, "train_cs_values.svg"))
    plt.close(fig)

    history = {
        "train_loss": train_losses,
        "val_loss": val_losses,
        "train_iou": train_ious,
        "val_iou": val_ious,
        "train_f1": train_f1_scores,
        "val_f1": val_f1_scores,
        "train_precision": train_precisions,
        "val_precision": val_precisions,
        "train_recall": train_recalls,
        "val_recall": val_recalls,
        "train_c1": train_c1_values,
        "train_c2": train_c2_values,
        "train_c3": train_c3_values,
        "train_c4": train_c4_values,
        "train_c5": train_c5_values,
        "train_s1": train_s1_values,
        "train_s2": train_s2_values,
        "train_s3": train_s3_values,
        "train_s4": train_s4_values,
        "train_s5": train_s5_values,
    }
    exp.save_history(history)

    return {
        "best_epoch": best_epoch,
        "best_val_iou": best_iou,
        "best_val_precision": best_val_precision,
        "best_val_recall": best_val_recall,
        "best_val_f1": best_val_f1,
        "train_duration_sec": round(duration_sec, 2),
        "train_duration": duration_str,
        "num_epochs": num_epochs,
        "final_train_iou": float(train_ious[-1]) if train_ious else None,
        "final_val_iou": float(val_ious[-1]) if val_ious else None,
        "final_train_f1": float(train_f1_scores[-1]) if train_f1_scores else None,
        "final_val_f1": float(val_f1_scores[-1]) if val_f1_scores else None,
        "checkpoint": exp.best_model_path,
    }
