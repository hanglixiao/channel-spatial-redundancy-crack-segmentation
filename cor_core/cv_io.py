# -*- coding: utf-8 -*-
"""
OpenCV read/write wrappers: support paths containing Chinese or other non-ASCII characters on Windows.

Responsibilities of this module:
  cv2.imread / cv2.imwrite cannot handle paths containing non-ASCII characters on Windows,
  so the byte stream is read/written with numpy instead and encoded/decoded with
  cv2.imdecode / cv2.imencode.

Main public functions:
  - imread  : read an image, same interface as cv2.imread
  - imwrite : write an image, same interface as cv2.imwrite

Call graph:
  Used uniformly by dataset, colormap, predict and evaluate for image reading and writing.
"""
from __future__ import annotations

import os

import cv2
import numpy as np


def imread(path: str, flags: int = cv2.IMREAD_COLOR):
    """
    Equivalent to cv2.imread, but handles Unicode paths via np.fromfile + imdecode.

    Args:
        path (str): image path, may contain Chinese characters.
        flags (int): read mode, default cv2.IMREAD_COLOR (3-channel BGR);
            commonly also cv2.IMREAD_GRAYSCALE (single channel), cv2.IMREAD_UNCHANGED (keep original channels and bit depth).

    Returns:
        np.ndarray | None: the decoded image, [H, W, 3] uint8 BGR for IMREAD_COLOR,
        [H, W] uint8 for IMREAD_GRAYSCALE; None if the file does not exist, is empty, or decoding fails.
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite(path: str, img: np.ndarray) -> bool:
    """
    Equivalent to cv2.imwrite, supports Unicode paths.

    Args:
        path (str): output path; the encoding format is determined by the extension, and ".png" encoding
            is used if there is no extension (no extension is appended to the file name itself).
        img (np.ndarray): image to save, [H, W] grayscale or [H, W, 3] BGR, usually uint8.

    Returns:
        bool: True if encoding and writing succeed, otherwise False. The parent directory must already exist.
    """
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    try:
        buf.tofile(path)
    except OSError:
        return False
    return True
