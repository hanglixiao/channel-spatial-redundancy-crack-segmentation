# -*- coding: utf-8 -*-
"""
cor_core
========

Training package for feature redundancy (channel / spatial) constraints in crack segmentation;
this is the core implementation of the Proposed method in the paper.

Method overview (the implementation in models / train is authoritative):
  For the features of each of the 5 U-Net encoder stages, compute the channel redundancy c_i
  and the spatial redundancy s_i (absolute value of the Pearson correlation coefficient),
  and fuse them as
      L_CS = α·mean(c) + (1−α)·mean(s)
  The total loss is
      L = (1−w)·L_seg + w·L_CS
  Main experiments: CUMT_Crack dataset, Dice loss, w=0.1, α∈{0.3,…,0.7} selected by validation-set IoU,
  Adam lr=1e-3, batch 8, 200 epochs, seed 42 (configuration in run_train.py and experiments/_protocol.py).

Submodules:
  - dataset         : image/label paired Dataset (SegmentationDataset) that reads the pre-sliced train/val/test splits
  - colormap        : color-map parsing and label encoding/decoding for multi-class color annotations (ColorMap, etc.)
  - cv_io           : OpenCV read/write wrappers that support non-ASCII (e.g. Chinese) paths (imread / imwrite)
  - models          : U-Net variants + the FRM redundancy measure, plus the comparison models of Sections 4.3.2 / 4.4
  - losses          : segmentation loss factory (build_loss)
  - train           : train_base (no redundancy term) / train_cor (with redundancy term) training loops
  - metrics         : Precision / Recall / F1 / IoU metrics (used during training and validation)
  - predict         : batch inference on the test set and saving of prediction maps
  - evaluate        : per-image comparison of prediction maps with ground truth to obtain test-set metrics
  - experiment      : output directory of a single experiment (ExperimentRun) and writing summary.txt to disk
  - exp_runner      : shared batch-experiment scheduling for experiments/sec4_*.py
  - ablation_report : aggregates test metrics from multiple experiment directories into a CSV comparison table and a line chart

Call graph:
  experiments/sec4_*.py → exp_runner → run_train.main()
    → dataset / models / losses / train → predict → evaluate → experiment.save_summary
  After the batch finishes: exp_runner.make_report → ablation_report.generate_comparison_report.
"""
