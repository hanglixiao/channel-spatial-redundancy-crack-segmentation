# -*- coding: utf-8 -*-
"""Experiment scripts for Chapter 4 of the paper.

Each sec4_*.py corresponds to the experiments of one section of Chapter 4 of the paper, and is run
from the opensource root directory with ``python experiments/<script name>.py``; the shared protocol
constants and directory naming rules are collected in _protocol.py, a single training run is done by
run_train.main(), and batch runs and summaries are done by cor_core.exp_runner.

  sec4_1_1_spatial_grid.py            4.1.1 number of spatial grid cells
  sec4_1_2_ablation.py                4.1.2 ablation (Base / C / S / CS)
  sec4_3_1_loss_compat.py             4.3.1 combination with other loss functions
  sec4_3_2_architectures.py           4.3.2 different network architectures
  sec4_3_3_crack_datasets.py          4.3.3 other crack datasets
  sec4_3_4_multiclass.py              4.3.4 multi-class defect datasets
  sec4_4_1_module_enhancement.py      4.4.1 comparison with module enhancement methods
  sec4_4_2_auxiliary_supervision.py   4.4.2 comparison with auxiliary supervision methods
"""
