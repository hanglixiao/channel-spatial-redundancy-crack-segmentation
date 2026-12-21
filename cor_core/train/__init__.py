# -*- coding: utf-8 -*-
"""
Training entry-point exports
============

  train_base — segmentation loss only (base models, 4.4 module enhancement methods)
  train_cor  — segmentation loss + auxiliary loss (c / s / cs models, 4.4 auxiliary supervision methods)
"""
from .train_base import train_and_validate as train_base
from .train_cor import train_and_validate as train_cor
