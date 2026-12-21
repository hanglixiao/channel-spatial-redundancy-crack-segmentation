# -*- coding: utf-8 -*-
"""
Segmentation dataset
====================

Responsibilities of this module:
  Read the training / validation / test sets that have "already been sliced and split",
  pair original images with annotations by file name, and return the image / label
  tensors required for PyTorch training.

  Note: this module performs no slicing, resizing or data augmentation. The 256×256 slicing
  (tiling) and the train / val / test split described in Section 3.1.3 of the paper must be done
  offline before the data are placed in data/ (see data/README.md); images are read here at
  their original size. All images within one batch must have the same size, otherwise the
  DataLoader cannot stack them.

Main public interfaces:
  - IMG_EXTS             : supported image extensions
  - SegmentationDataset  : torch Dataset; __getitem__ returns {"image", "label"}

Call graph:
  - Used by run_train.main() to build train_loader (batch=BATCH_SIZE, shuffle=True)
    and val_loader (batch=1, shuffle=False); the test set does not go through this module:
    predict.predict reads test/images directly and evaluate reads test/labels directly.
  - Label decoding is delegated to colormap.decode_label_image, image reading to cv_io.imread.

Expected directory structure (root_dir points to one of train / val / test):

    data/<DATASET_NAME>/          # e.g. data/CUMT_Crack
      train/
        images/   # color original images (jpg/png/...)
        labels/   # annotation images
      val/
        images/
        labels/
      test/
        images/
        labels/

Annotation modes (consistent with colormap.decode_label_image):
  1) Binary (default): grayscale image, pixel >128 → crack (1), otherwise background (0); label shape [1,H,W]
  2) Color multi-class: a ColorMap is provided (e.g. Multiple_Categories.txt), label → one-hot [C,H,W]
  3) Index multi-class: num_classes>1 and no ColorMap; the grayscale pixel value is the class_id → one-hot [C,H,W]

Pairing rule: match by file-name stem (extension removed), e.g. images/0001.jpg and
labels/0001.png form a pair; images that exist only in images/ with no label of the same stem
in labels/ are silently skipped.
"""
from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from cor_core.colormap import ColorMap, decode_label_image
from cor_core.cv_io import imread


# Supported image extensions (case-insensitive)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def _stem(name: str) -> str:
    """
    Return the file name without its extension, used for image/label pairing.

    Args:
        name (str): file name, e.g. "0001.jpg".

    Returns:
        str: the part before the last extension, e.g. "0001".
    """
    return os.path.splitext(name)[0]


def _list_images(folder: str):
    """
    List all valid image files in a directory, sorted by name.

    Args:
        folder (str): directory path.

    Returns:
        list[str]: file names (without directory) whose extension is in IMG_EXTS, in ascending
            string order; an empty list if the directory does not exist.
    """
    if not os.path.isdir(folder):
        return []
    return sorted(
        f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS)
    )


class SegmentationDataset(Dataset):
    """
    Segmentation dataset (torch Dataset).

    Each sample is returned as a dict:
      - image: torch.float32, shape [3, H, W], BGR channel order (read by OpenCV, not converted to RGB),
               pixel values /255 normalized to [0, 1], no mean/std standardization
      - label: torch.float32
          binary      → [1, H, W], values 0/1
          multi-class → [num_classes, H, W], one-hot (exactly one channel is 1 per pixel)

    After stacking by the DataLoader these become [B, 3, H, W] and [B, C, H, W].

    Attributes:
      - color_map (ColorMap | None): color multi-class mapping; None means binary or index multi-class.
      - num_classes (int): number of label channels. 1 means binary.
      - pairs (list[tuple[str, str]]): list of (image path, label path); paths are joined from root_dir
        and sorted by image file name.
    """

    def __init__(
        self,
        root_dir: str,
        color_map: Optional[ColorMap] = None,
        num_classes: Optional[int] = None,
    ):
        """
        Args:
            root_dir (str): directory of one split (train / val / test), which must contain images/ and labels/.
            color_map (ColorMap | None): default None. If provided, annotations are read as color multi-class,
                the number of classes is taken from color_map.num_classes, and num_classes is ignored.
            num_classes (int | None): default None. Only effective when there is no color_map:
                >1 means index multi-class (grayscale pixel value is the class_id); None or <=1 means binary.
                run_train passes OUT_FEATURES.

        Raises:
            FileNotFoundError: images/ or labels/ does not exist.
            RuntimeError: no image/label pair can be formed.
        """
        images_dir = os.path.join(root_dir, "images")
        labels_dir = os.path.join(root_dir, "labels")
        if not os.path.isdir(images_dir) or not os.path.isdir(labels_dir):
            raise FileNotFoundError(f"images/ and labels/ are required: {root_dir}")

        # Determine the number of label channels: color map first, then explicit num_classes(>1), otherwise binary(1)
        self.color_map = color_map
        if color_map is not None:
            self.num_classes = color_map.num_classes
        elif num_classes is not None and int(num_classes) > 1:
            self.num_classes = int(num_classes)
        else:
            self.num_classes = 1

        # label: stem → actual file name (if one stem has several extensions, the later one in sort order overrides)
        lab_map = {_stem(f): f for f in _list_images(labels_dir)}
        self.pairs = []
        for img_name in _list_images(images_dir):
            st = _stem(img_name)
            # Images without a corresponding annotation are skipped without raising an error
            if st not in lab_map:
                continue
            self.pairs.append(
                (
                    os.path.join(images_dir, img_name),
                    os.path.join(labels_dir, lab_map[st]),
                )
            )
        if not self.pairs:
            raise RuntimeError(f"No image/label pairs found: {root_dir}")

    def __len__(self):
        """Return the number of successfully paired samples."""
        return len(self.pairs)

    def __getitem__(self, idx):
        """
        Read the idx-th sample.

        Args:
            idx (int | torch.Tensor): sample index; a 0-dim tensor is converted to int.

        Returns:
            dict: {"image": [3, H, W] float32 ∈ [0, 1],
                   "label": [num_classes, H, W] float32, 0/1 or one-hot}
        """
        if torch.is_tensor(idx):
            idx = int(idx.item())
        image_path, label_path = self.pairs[idx]

        # OpenCV defaults to BGR; cv_io.imread supports non-ASCII paths. img: [H, W, 3] uint8 ∈ [0, 255]
        img = imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read image: {image_path}")

        # Normalize to [0, 1] and convert to channel-first: [H, W, 3] → [3, H, W]
        img = np.float32(img) / 255.0
        img = np.transpose(img, (2, 0, 1))

        # Label: binary [1, H, W] 0/1; multi-class [C, H, W] one-hot; both float32
        label = decode_label_image(
            label_path,
            color_map=self.color_map,
            num_classes=self.num_classes,
        )

        return {
            "image": torch.from_numpy(img),
            "label": torch.from_numpy(label),
        }
