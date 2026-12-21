# -*- coding: utf-8 -*-
"""
Class color mapping
===================

Responsibilities of this module:
  Parse the color-map file of multi-class color annotations and convert between
  "color annotation image / class-index map / one-hot"; it is also responsible for the unified
  decoding of training labels (binary / color multi-class / index multi-class).
  Used for the multi-class defect experiments of Section 4.3.4 of the paper (CUMT2533, S2DS)
  and for label reading in all binary crack experiments.

Main public interfaces:
  - ColorMap             : immutable mapping RGB ↔ class_id ↔ class name
  - load_color_map       : load a ColorMap from a text file
  - resolve_color_map    : returns None for an empty path; relative paths are resolved against the project root and then loaded
  - color_label_to_index : BGR color annotation → [H,W] class index
  - index_to_color_bgr   : [H,W] class index → BGR color image (used by predict to save multi-class results)
  - index_to_one_hot     : [H,W] class index → [C,H,W] one-hot
  - decode_label_image   : read one annotation file and convert it into a training label array

Call graph:
  - run_train.main() calls resolve_color_map(COLOR_MAP_FILE, project root);
  - dataset.SegmentationDataset calls decode_label_image;
  - evaluate calls color_label_to_index; predict calls index_to_color_bgr;
  - image reading relies on cv_io.imread.

Map-file format (e.g. data/CUMT2533/Multiple_Categories.txt), one entry per line:

    R G B class_id class_name
    0 0 0 0 background
    255 255 255 1 crack
    ...

  - Lines starting with "#" and empty lines are ignored; a header line whose first column is "R" or "R," is skipped;
  - class_name may contain spaces (columns 5 onward are joined with spaces); if omitted, class_id is used as the name;
  - number of classes num_classes = max(class_id) + 1 (including background 0).

R G B in the file are in RGB order; OpenCV reads images as BGR, and the conversion is done internally.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from cor_core.cv_io import imread


# RGB triple, each component 0..255
RGB = Tuple[int, int, int]


@dataclass(frozen=True)
class ColorMap:
    """
    RGB → class_id mapping; num_classes = max(class_id)+1.

    Fields:
      - rgb_to_id (dict[RGB, int]): color (RGB order) → class id.
      - id_to_rgb (dict[int, RGB]): class id → color (if the same id appears on several lines, the color of the last line is kept).
      - id_to_name (dict[int, str]): class id → class name, used in logs and evaluation output.
    """

    rgb_to_id: Dict[RGB, int]
    id_to_rgb: Dict[int, RGB]
    id_to_name: Dict[int, str]

    @property
    def num_classes(self) -> int:
        """Number of classes (including background) = max class_id + 1; 0 if the mapping is empty."""
        if not self.id_to_rgb:
            return 0
        return max(self.id_to_rgb.keys()) + 1

    def names(self) -> List[str]:
        """
        Return the list of class names in class_id order 0..num_classes-1;
        ids missing from the mapping are replaced by their numeric string.
        """
        return [self.id_to_name.get(i, str(i)) for i in range(self.num_classes)]


def load_color_map(path: str) -> ColorMap:
    """
    Load a color map from a text file.

    Args:
        path (str): path of the map file, UTF-8 encoded; format described in the module docstring.

    Returns:
        ColorMap: the parsed mapping.

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: a line has fewer than 4 columns, a value cannot be parsed, or the file contains no valid mapping line.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Color map file does not exist: {path}")

    rgb_to_id: Dict[RGB, int] = {}
    id_to_rgb: Dict[int, RGB] = {}
    id_to_name: Dict[int, str] = {}

    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            # Skip empty lines and comment lines
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            # Skip the header line
            if parts[0].upper() in ("R", "R,"):
                continue
            if len(parts) < 4:
                raise ValueError(f"Malformed color map line (L{line_no}): {raw!r}")
            try:
                r, g, b = int(parts[0]), int(parts[1]), int(parts[2])
                cid = int(parts[3])
            except ValueError as e:
                raise ValueError(f"Failed to parse color map line (L{line_no}): {raw!r}") from e
            # Columns 5 onward form the class name (spaces allowed); if omitted, use the id string
            name = " ".join(parts[4:]) if len(parts) > 4 else str(cid)
            rgb = (r, g, b)
            rgb_to_id[rgb] = cid
            id_to_rgb[cid] = rgb
            id_to_name[cid] = name

    if not id_to_rgb:
        raise ValueError(f"Color map is empty: {path}")
    return ColorMap(rgb_to_id=rgb_to_id, id_to_rgb=id_to_rgb, id_to_name=id_to_name)


def _rgb_lookup_table(color_map: ColorMap) -> np.ndarray:
    """
    Building a sparse 256^3 lookup table is impractical; vectorize with the dict instead:
    return (N,3) colors and (N,) ids, used by color_label_to_index for per-color matching.

    Args:
        color_map (ColorMap): color map.

    Returns:
        tuple[np.ndarray, np.ndarray]: (colors, ids).
            colors: [N, 3] int32, RGB order; ids: [N] int32, row-aligned with colors.
            (The return type annotation says np.ndarray, but a 2-tuple is actually returned.)
    """
    colors = np.array(list(color_map.rgb_to_id.keys()), dtype=np.int32)
    ids = np.array(list(color_map.rgb_to_id.values()), dtype=np.int32)
    return colors, ids


def color_label_to_index(label_bgr: np.ndarray, color_map: ColorMap) -> np.ndarray:
    """
    BGR color annotation → class-index map [H,W] int64.
    Colors not present in the mapping are treated as background (0).

    A color matches only if it is exactly equal to the mapping (no tolerance), so annotation images
    should be saved in a lossless format (e.g. PNG); intermediate colors produced by JPEG compression
    would be treated as background.

    Args:
        label_bgr (np.ndarray): [H, W, 3] uint8, BGR order (read by OpenCV).
        color_map (ColorMap): color map.

    Returns:
        np.ndarray: [H, W] int64, values are class_ids from the mapping; unmatched pixels are 0.

    Raises:
        ValueError: the input is not a 3-channel image.
    """
    if label_bgr.ndim != 3 or label_bgr.shape[2] != 3:
        raise ValueError(f"Expected a 3-channel BGR annotation, got shape={label_bgr.shape}")

    # BGR → RGB, consistent with the color order of the map file; flatten to [H*W, 3]
    rgb = cv2.cvtColor(label_bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    flat = rgb.reshape(-1, 3).astype(np.int32)
    out = np.zeros(flat.shape[0], dtype=np.int64)

    colors, ids = _rgb_lookup_table(color_map)
    # Per-color matching: pixels whose three components are all equal get the corresponding class_id
    for i in range(len(ids)):
        mask = (
            (flat[:, 0] == colors[i, 0])
            & (flat[:, 1] == colors[i, 1])
            & (flat[:, 2] == colors[i, 2])
        )
        out[mask] = int(ids[i])
    return out.reshape(h, w)


def index_to_color_bgr(index_map: np.ndarray, color_map: ColorMap) -> np.ndarray:
    """
    Class-index map [H,W] → BGR uint8 color image.

    Args:
        index_map (np.ndarray): [H, W] integer class indices.
        color_map (ColorMap): color map (id_to_rgb is used).

    Returns:
        np.ndarray: [H, W, 3] uint8, BGR order, can be saved directly with cv_io.imwrite;
        ids not present in the mapping stay black (0, 0, 0).
    """
    h, w = index_map.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for cid, rgb in color_map.id_to_rgb.items():
        # The map file is RGB, OpenCV writing requires BGR
        bgr = (rgb[2], rgb[1], rgb[0])
        out[index_map == cid] = bgr
    return out


def index_to_one_hot(index_map: np.ndarray, num_classes: int) -> np.ndarray:
    """
    [H,W] int → [C,H,W] float32 one-hot.

    Args:
        index_map (np.ndarray): [H, W] integer class indices.
        num_classes (int): number of classes C (including background).

    Returns:
        np.ndarray: [C, H, W] float32, channel c is (index_map == c), values 0/1;
        pixels outside 0..C-1 are 0 in all channels.
    """
    oh = np.zeros((num_classes,) + index_map.shape, dtype=np.float32)
    for c in range(num_classes):
        oh[c] = (index_map == c).astype(np.float32)
    return oh


def decode_label_image(
    label_path: str,
    color_map: Optional[ColorMap] = None,
    num_classes: int = 1,
) -> np.ndarray:
    """
    Read an annotation and convert it into a numpy array for training:
      - binary (num_classes==1, no color_map): [1,H,W] float 0/1 (grayscale >128)
      - color multi-class (color_map): [C,H,W] one-hot
      - index multi-class (num_classes>1, no color_map): grayscale pixel is the class_id → one-hot

    Args:
        label_path (str): path of the annotation file.
        color_map (ColorMap | None): default None. If provided, decode as color multi-class, C = color_map.num_classes.
        num_classes (int): default 1 (binary). Without color_map, >1 means index multi-class.

    Returns:
        np.ndarray: float32 label array, binary [1, H, W] 0/1; multi-class [C, H, W] one-hot.

    Raises:
        RuntimeError: failed to read the annotation file.
    """
    if color_map is not None:
        # [H,W,3] BGR → [H,W] class_id → [C,H,W] one-hot
        lab = imread(label_path, cv2.IMREAD_COLOR)
        if lab is None:
            raise RuntimeError(f"Failed to read annotation: {label_path}")
        idx = color_label_to_index(lab, color_map)
        return index_to_one_hot(idx, color_map.num_classes)

    if num_classes > 1:
        lab = imread(label_path, cv2.IMREAD_UNCHANGED)
        if lab is None:
            raise RuntimeError(f"Failed to read annotation: {label_path}")
        if lab.ndim == 3:
            # If it was mistakenly saved in color but no mapping is provided, approximate with a single channel
            lab = cv2.cvtColor(lab, cv2.COLOR_BGR2GRAY)
        idx = lab.astype(np.int64)
        return index_to_one_hot(idx, num_classes)

    # Binary: grayscale threshold 128, <=128 → 0 (background), >128 → 1 (crack); [H,W] → [1,H,W]
    lab = imread(label_path, cv2.IMREAD_GRAYSCALE)
    if lab is None:
        raise RuntimeError(f"Failed to read annotation: {label_path}")
    lab = lab.copy()
    lab[lab <= 128] = 0
    lab[lab > 128] = 1
    return np.expand_dims(lab, 0).astype(np.float32)


def resolve_color_map(
    path: Optional[str],
    project_root: Optional[str] = None,
) -> Optional[ColorMap]:
    """
    Empty path → None; relative paths are resolved relative to project_root.

    Args:
        path (str | None): path of the map file (COLOR_MAP_FILE of run_train); None or a blank string
            means a binary task without a mapping.
        project_root (str | None): default None. Base directory for relative paths (run_train passes the
            opensource root directory); if None, relative paths are resolved against the current working directory.

    Returns:
        ColorMap | None: the loaded mapping, or None.
    """
    if path is None:
        return None
    path = str(path).strip()
    if not path:
        return None
    if not os.path.isabs(path) and project_root:
        path = os.path.normpath(os.path.join(project_root, path))
    return load_color_map(path)
