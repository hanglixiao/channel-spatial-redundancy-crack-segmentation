# -*- coding: utf-8 -*-
"""
Training loop with auxiliary loss (train_cor)
================================

The c / s / cs models and the auxiliary supervision methods of Section 4.4 are all trained here, with the weight w fixed throughout:

  total = (1 − w) · seg_loss + w · scores

scores is the auxiliary term returned by the model (the CS loss for the cs models). The best weights are saved each epoch by validation-set IoU;
results are written to the ExperimentRun directory structure, and a summary dict including the training duration is returned.

Convention for the model's training-mode return value (see C_FC / S_FC / CS_FC_1 / backbone_cor.pack_cor_output):
    output_tuple = (out, scores, c1, c2, c3, c4, c5, s1, s2, s3, s4, s5)
    out    : segmentation probability map [B, K, H, W] (after Sigmoid / Softmax)
    scores : 0-dim tensor, the auxiliary term added to the total loss
    c_k/s_k: channel / spatial redundancy of the k-th encoder stage, used only for logging curves

Training metrics are computed per batch and then averaged over batches (see metrics.segmentation_metrics).

Output files (directories determined by ExperimentRun):
    best_model_path            state_dict with the best validation-set IoU
    fig_dir/*.svg              loss / IoU / F1 / Recall / Precision / redundancy curves, and the C1..C5, S1..S5 training curves
    history (save_history)     per-epoch metric sequences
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
    weight=0.1,
) -> Dict[str, Any]:
    """
    Args:
        model: model that returns a 12-tuple in training mode (see the module docstring).
        train_loader / val_loader: each batch is a dict, "image" [B, C, H, W], "label" [B, K, H, W].
        optimizer: optimiser (Adam in this work, lr = 1e-3).
        loss_fn: main segmentation loss L_seg (Dice by default in this work); inputs are the probability map and the label.
        num_epochs: number of training epochs (200 in this work).
        patience: the best weights are selected by validation-set IoU only within the last patience epochs (= num_epochs means the whole run).
            Note that this is not early stopping: training always runs for the full num_epochs regardless of patience.
        exp: ExperimentRun, provides the save paths for weights, figures and history.
        train_on_gpu: if True, the data are moved to the GPU (the model must be .cuda()'d beforehand).
        weight: auxiliary weight w (0.1 in this work).

    Returns:
        summary dict: the best epoch and its validation-set IoU / Precision / Recall / F1, the training duration,
        the training/validation IoU and F1 of the last epoch, the weights path, etc.; written to summary.json by the caller.
    """
    weight = float(weight)
    print(f"Auxiliary loss weight w={weight} (fixed throughout)")

    # Metric sequences with one value per epoch, used for plotting curves and saving history
    train_losses, val_losses = [], []
    train_seg_losses = []
    train_ious, train_recalls, train_f1_scores, train_precisions = [], [], [], []
    val_ious, val_recalls, val_f1_scores, val_precisions = [], [], [], []
    train_red_values = []
    val_red_values = []

    # train_c_values[k] / train_s_values[k]: per-epoch mean redundancy of stage k+1
    train_c_values = [[] for _ in range(5)]
    train_s_values = [[] for _ in range(5)]

    best_iou = 0.0
    best_epoch = 0
    best_val_precision = best_val_recall = best_val_f1 = 0.0

    start_time = time.time()

    for epoch in range(num_epochs):
        # ---------------- Training phase ----------------
        model.train()
        train_loss_sum = 0.0
        train_seg_sum = 0.0
        train_red_sum = 0.0
        train_precision_sum = train_recall_sum = train_f1_sum = train_iou_sum = 0.0
        c_sums = [0.0] * 5
        s_sums = [0.0] * 5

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
                scores = output_tuple[1]         # auxiliary term, L_CS for the cs models
                cs_vals = output_tuple[2:7]      # c1..c5
                ss_vals = output_tuple[7:12]     # s1..s5

                # Total loss L = (1 − w) · L_seg + w · L_aux (the joint loss in the paper's equation)
                seg_loss = loss_fn(m_label_out_, target_labels.float())
                train_loss = (1 - weight) * seg_loss + weight * scores
                train_loss.backward()
                optimizer.step()

                # Training-set metrics: P / R / F1 / IoU of the current batch
                p, r, f1, iou = segmentation_metrics(
                    m_label_out_.detach().cpu().numpy(),
                    target_labels.detach().cpu().numpy(),
                )

                train_loss_sum += train_loss.item()
                train_seg_sum += seg_loss.item()
                train_red_sum += float(scores.detach().item())
                train_precision_sum += p
                train_recall_sum += r
                train_f1_sum += f1
                train_iou_sum += iou
                for k in range(5):
                    c_sums[k] += cs_vals[k].item()
                    s_sums[k] += ss_vals[k].item()

                pbar.update(1)
                n = i_batch + 1
                pbar.set_postfix(
                    {
                        "Loss": f"{train_loss_sum / n:.4f}",
                        "IoU": f"{train_iou_sum / n:.4f}",
                        "Red": f"{train_red_sum / n:.4f}",
                    }
                )

        # Metrics of this epoch = average over all batches
        n_train = len(train_loader)
        train_losses.append(train_loss_sum / n_train)
        train_seg_losses.append(train_seg_sum / n_train)
        train_red_values.append(train_red_sum / n_train)
        train_precisions.append(train_precision_sum / n_train)
        train_recalls.append(train_recall_sum / n_train)
        train_f1_scores.append(train_f1_sum / n_train)
        train_ious.append(train_iou_sum / n_train)
        for k in range(5):
            train_c_values[k].append(c_sums[k] / n_train)
            train_s_values[k].append(s_sums[k] / n_train)

        # ---------------- Validation phase ----------------
        # The validation loss counts L_seg only, without the auxiliary term
        model.eval()
        val_loss_sum = val_precision_sum = val_recall_sum = 0.0
        val_f1_sum = val_iou_sum = 0.0
        val_red_sum = 0.0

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

                    # inference=False: the auxiliary term is also computed during validation, to log the validation-set redundancy curve
                    output_tuple = model(images_batch, inference=False)
                    m_label_out_ = output_tuple[0]
                    scores = output_tuple[1]
                    val_loss = loss_fn(m_label_out_, target_labels.float())

                    p, r, f1, iou = segmentation_metrics(
                        m_label_out_.detach().cpu().numpy(),
                        target_labels.detach().cpu().numpy(),
                    )

                    val_loss_sum += val_loss.item()
                    val_red_sum += float(scores.detach().item())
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
                            "Red": f"{val_red_sum / n:.4f}",
                            "F1": f"{val_f1_sum / n:.4f}",
                        }
                    )

        n_val = len(val_loader)
        val_iou_avg = val_iou_sum / n_val
        val_losses.append(val_loss_sum / n_val)
        val_ious.append(val_iou_avg)
        val_red_values.append(val_red_sum / n_val)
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
    _save_curve(
        train_red_values, val_red_values, "Redundancy",
        "Train vs Val Redundancy (scores)", "redundancy_curve.svg",
    )

    # 2×5 subplots: top row C1..C5 (channel redundancy), bottom row S1..S5 (spatial redundancy), all per-epoch means on the training set
    fig = plt.figure(figsize=(20, 8))
    cor_labels = [f"C{k + 1}" for k in range(5)] + [f"S{k + 1}" for k in range(5)]
    all_cor = train_c_values + train_s_values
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
        "cor_weight": weight,
        "train_loss": train_losses,
        "train_seg_loss": train_seg_losses,
        "train_redundancy": train_red_values,
        "val_redundancy": val_red_values,
        "val_loss": val_losses,
        "train_iou": train_ious,
        "val_iou": val_ious,
        "train_f1": train_f1_scores,
        "val_f1": val_f1_scores,
        "train_precision": train_precisions,
        "val_precision": val_precisions,
        "train_recall": train_recalls,
        "val_recall": val_recalls,
    }
    for k in range(5):
        history[f"train_c{k + 1}"] = train_c_values[k]
    for k in range(5):
        history[f"train_s{k + 1}"] = train_s_values[k]
    exp.save_history(history)

    # summary: best_* corresponds to the epoch whose weights were saved, final_* to the last epoch
    return {
        "best_epoch": best_epoch,
        "best_val_iou": best_iou,
        "best_val_precision": best_val_precision,
        "best_val_recall": best_val_recall,
        "best_val_f1": best_val_f1,
        "train_duration_sec": round(duration_sec, 2),
        "train_duration": duration_str,
        "num_epochs": num_epochs,
        "cor_weight": weight,
        "final_train_iou": float(train_ious[-1]) if train_ious else None,
        "final_val_iou": float(val_ious[-1]) if val_ious else None,
        "final_train_f1": float(train_f1_scores[-1]) if train_f1_scores else None,
        "final_val_f1": float(val_f1_scores[-1]) if val_f1_scores else None,
        "checkpoint": exp.best_model_path,
    }
