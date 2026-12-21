# -*- coding: utf-8 -*-
"""
Inference module
================

Responsibilities of this module:
  Run segmentation inference on the images in a given directory one by one and save the prediction
  maps, while measuring the average inference time and FPS.

Main public functions:
  - predict : batch inference and saving of prediction masks

Call graph:
  - After training, run_train.main() loads <exp>/best_model.pt (the best weights selected by
    validation-set IoU), calls predict on data/<DATASET>/test/images and writes the output to
    <exp>/predictions/;
  - evaluate.evaluate_predictions then compares predictions/ with test/labels to compute the test-set metrics.
  - Image reading/writing uses cv_io (supports non-ASCII paths); multi-class coloring uses colormap.index_to_color_bgr.

Output file conventions:
  - File name: <original image stem>.png (always saved as PNG regardless of the original extension)
  - Binary (out_features==1): single-channel grayscale PNG, foreground 255 / background 0, threshold 0.5
  - Multi-class: argmax → if a ColorMap is provided, a color BGR PNG is written, otherwise a grayscale
    class-index image (pixel value = class_id)

Preprocessing is identical to dataset.SegmentationDataset: BGR, /255 normalized to [0, 1], no standardization,
original-size input.

Note: inference=True must be passed when calling the model (the model then returns only the segmentation
probability map and does not compute the redundancy terms).
"""
from __future__ import annotations

import os
import time
from typing import Optional

import cv2
import numpy as np
import torch

from cor_core.colormap import ColorMap, index_to_color_bgr
from cor_core.cv_io import imread, imwrite


def predict(
    model,
    input_dir,
    output_dir,
    device=None,
    color_map: Optional[ColorMap] = None,
):
    """
    Batch inference and saving of prediction masks.

    Args:
        model (torch.nn.Module): a constructed segmentation network (weights should already be loaded);
            must support model(x, inference=True) and return a probability map [1, C, H, W] with values in [0, 1].
        input_dir (str): directory of images to predict; only files with extensions jpg/jpeg/png/bmp/tif/tiff
            are processed, in file-name order; images that fail to load are skipped.
        output_dir (str): directory for saving prediction results (created if it does not exist).
        device (torch.device | None): default None, automatically selects CUDA (if available), otherwise CPU.
        color_map (ColorMap | None): default None. Used for coloring in the multi-class case; if None,
            multi-class results are written as index maps. Not used for binary.

    Returns:
        None. Results are written to output_dir; the console prints the number of images, the average
        per-image inference time and FPS.
        Timing includes only the model forward pass (the model(...) call), not image reading,
        preprocessing or writing.
    """
    os.makedirs(output_dir, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    total_inference_time = 0.0
    num_images = 0
    names = sorted(
        f for f in os.listdir(input_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))
    )

    with torch.no_grad():
        for f in names:
            # [H, W, 3] uint8, BGR
            image = imread(os.path.join(input_dir, f), cv2.IMREAD_COLOR)
            if image is None:
                continue

            # Same preprocessing as in training: [H,W,3] → [3,H,W] → [1,3,H,W], float32 ∈ [0, 1]
            img = np.float32(image) / 255.0
            img = np.transpose(img, (2, 0, 1))
            img = np.expand_dims(img, 0)
            x_input = torch.from_numpy(img).to(device)

            # probs: [1, C, H, W], Sigmoid probabilities for binary, channel-wise Softmax probabilities for multi-class
            start_time = time.time()
            probs = model(x_input, inference=True)
            total_inference_time += time.time() - start_time
            num_images += 1

            out_path = os.path.join(output_dir, os.path.splitext(f)[0] + ".png")
            probs_np = probs.detach().cpu().numpy()
            c = probs_np.shape[1]

            if c <= 1:
                # Binary: threshold 0.5 → 0/255, save [H, W] uint8
                mask = (probs_np > 0.5).astype(np.uint8) * 255
                imwrite(out_path, mask[0, 0])
            else:
                # Multi-class: channel argmax → [H, W] class indices, values 0..C-1
                idx = np.argmax(probs_np[0], axis=0).astype(np.int64)
                if color_map is not None:
                    # Color according to the color map, [H, W, 3] uint8 BGR
                    color = index_to_color_bgr(idx, color_map)
                    imwrite(out_path, color)
                else:
                    # No mapping: save the grayscale index image directly (pixel value = class_id)
                    imwrite(out_path, idx.astype(np.uint8))

    if num_images > 0:
        avg_t = total_inference_time / num_images
        print(f"Inference done: {num_images} images, average {avg_t:.4f}s/image, FPS={1.0/avg_t:.2f}")
    else:
        print(f"No images found: {input_dir}")
