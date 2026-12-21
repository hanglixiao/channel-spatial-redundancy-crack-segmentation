# -*- coding: utf-8 -*-
"""
Adapters for the comparison methods of Section 4.4
==================================================

Connect the "module enhancement / auxiliary supervision" U-Net variants to the train_base / train_cor
interfaces of this project:

  train_base  → (out, c1..c5, s1..s5)
  train_cor   → (out, scores, c1..c5, s1..s5)
  inference   → out

Module enhancement methods have no auxiliary loss (USE_COR=False); auxiliary supervision methods use their
own auxiliary loss (DeCov / SCD / MFD / FC-Loss) as scores (USE_COR=True). In both cases c/s are filled
with 0 as placeholders.

Corresponds to Sections 4.4.1 (module enhancement) and 4.4.2 (auxiliary supervision) of the paper:
  - Module enhancement: wrapped by EnhancementAdapter and trained with train_base; the total loss is L_seg only;
  - Auxiliary supervision: wrapped by AuxDecorrelationAdapter and trained with train_cor;
    the total loss is L = (1 − w)·L_seg + w·scores, where scores is the method's own auxiliary loss
    (not the L_CS of the Proposed method), and w is given by COR_WEIGHT in the experiment script.
  c1..c5 / s1..s5 only keep the output tuple format identical to the Proposed model (redundancy curves in
  the training log); these methods do not compute the FRM redundancy, so all of them are filled with 0.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _zero_redundancy(device, dtype):
    """
    Create 10 zero-dimensional zero tensors as placeholders for c1..c5 and s1..s5.

    Args:
        device / dtype: device and data type matching the model output.

    Returns:
        A tuple of length 10, each element being the scalar tensor 0.
    """
    z = torch.zeros((), device=device, dtype=dtype)
    return (z,) * 10  # c1..c5, s1..s5


class EnhancementAdapter(nn.Module):
    """
    Wraps a module enhancement U-Net (4.4.1) that outputs only the segmentation map.

    USE_COR = False: trained with train_base, using only the segmentation loss.

    Args:
        net: module enhancement UNetModel instance (forward returns only the segmentation map).
    """

    USE_COR = False

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x, inference=False):
        """
        Args:
            x: input image [B, C_in, H, W].
            inference: if True, return only the segmentation map.

        Returns:
            inference=True: segmentation probability map [B, out_features, H, W];
            inference=False: (segmentation probability map, 10 zero scalars), i.e. (out, c1..c5, s1..s5).
        """
        out = self.net(x, inference=True)  # Enhancement models have no auxiliary branch; always called in inference mode
        if inference:
            return out
        return (out,) + _zero_redundancy(out.device, out.dtype)


class AuxDecorrelationAdapter(nn.Module):
    """
    Wraps an auxiliary supervision U-Net (4.4.2): training mode (seg, aux_loss) → (seg, scores=aux_loss, c/s placeholders).

    USE_COR = True: trained with train_cor; scores is added to the total loss with weight w.

    Args:
        net: auxiliary supervision UNetModel_*; forward(x, inference=False) returns (seg, aux_loss).
    """

    USE_COR = True

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x, inference=False):
        """
        Args:
            x: input image [B, C_in, H, W].
            inference: if True, return only the segmentation map (the auxiliary loss is not computed).

        Returns:
            inference=True: segmentation probability map [B, out_features, H, W];
            inference=False: (segmentation probability map, scores scalar, 10 zero scalars),
            i.e. (out, scores, c1..c5, s1..s5).
        """
        if inference:
            return self.net(x, inference=True)
        out, scores = self.net(x, inference=False)  # scores is the auxiliary loss of this method (scalar)
        return (out, scores) + _zero_redundancy(out.device, out.dtype)


def patch_out_activation(net: nn.Module, out_features: int) -> nn.Module:
    """
    Replace the output layer with a 1×1 convolution + Sigmoid (binary) / Softmax (multi-class), consistent with the U-Net model.

    The output layers of the original comparison implementations are mostly fixed to Sigmoid; here they are
    unified according to out_features to support multi-class experiments.
    If net has no out_layer or no Conv2d can be found in it, net is returned unchanged.

    Args:
        net: network to modify (net.out_layer is replaced in place).
        out_features: number of output classes.

    Returns:
        The modified net.
    """
    if not hasattr(net, "out_layer"):
        return net
    features = None
    for m in net.out_layer.modules():
        if isinstance(m, nn.Conv2d):
            features = m.in_channels  # Take the number of input channels of the original output convolution
            break
    if features is None:
        return net
    act = nn.Softmax(dim=1) if out_features > 1 else nn.Sigmoid()
    net.out_layer = nn.Sequential(
        nn.Conv2d(features, out_features, kernel_size=1),
        act,
    )
    return net


def build_enhancement_model(
    unet_cls,
    in_features: int,
    out_features: int,
    init_features: int,
    **kwargs,
):
    """
    Build a module enhancement U-Net; the keys in enh_extra are passed to the corresponding UNetModel.

    Args:
        unet_cls: module enhancement UNetModel class (se / cbam / Ghost / LAR / scc).
        in_features / out_features / init_features: input channels, number of output classes, channels of the first stage.
        **kwargs: all arguments passed in by build_model; only enh_extra (dict) is used, the rest is ignored.

    Returns:
        An EnhancementAdapter instance.
    """
    enh = dict(kwargs.get("enh_extra") or {})
    net = unet_cls(in_features, out_features, init_features, **enh)
    net = patch_out_activation(net, out_features)
    return EnhancementAdapter(net)


def build_aux_model(
    unet_cls,
    in_features: int,
    out_features: int,
    init_features: int,
    **_ignored,
):
    """
    Build an auxiliary supervision U-Net.

    Args:
        unet_cls: auxiliary supervision UNetModel_* class, or a factory function taking (in_c, out_c, init_f)
            (FC-Loss / SCD inject their own hyperparameters through factory functions).
        in_features / out_features / init_features: input channels, number of output classes, channels of the first stage.
        **_ignored: other arguments are ignored.

    Returns:
        An AuxDecorrelationAdapter instance.
    """
    net = unet_cls(in_features, out_features, init_features)
    net = patch_out_activation(net, out_features)
    return AuxDecorrelationAdapter(net)
