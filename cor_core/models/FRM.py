# -*- coding: utf-8 -*-
"""
Feature Redundancy Measure (FRM) -- Section 2.1 of the paper
================================================================

For one layer of encoder features X ∈ R^{N×C×H×W}, two parameter-free, differentiable scalars are computed simultaneously:

  Channel redundancy c (2.1.1):
    [N, C, H, W] → adaptive average pooling to P×P (P = channel_pool, default 16)
                 → reshape to [N, C, P*P]
                 → pairwise Pearson correlation matrix between channels [N, C, C]
                 → mean of |r| over the upper triangle (excluding self-correlation), averaged over the batch → c ∈ [0, 1]

  Spatial redundancy s (2.1.2):
    [N, C, H, W] → second adaptive average pooling to an n×n grid (n = √num_patches, default 4×4)
                 → flatten and transpose to [N, n*n, C] (the channel responses of each grid cell form its feature vector)
                 → pairwise Pearson correlation matrix between grid cells [N, n*n, n*n]
                 → keep only grid-cell pairs with Chebyshev distance ≥ spatial_min_dist (default 2, i.e. the 8-neighbourhood is excluded),
                   and take the mean of |r| → s ∈ [0, 1]
                   (a 4×4 grid has 120 pairs in total, 42 of which are adjacent, so 78 pairs are kept)

Both branches use all channels of the layer.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _far_triu_indices(n_h: int, n_w: int, min_dist: int, device=None):
    """
    On an n_h×n_w grid numbered in row-major order, collect the indices of grid-cell pairs that are
    "in the upper triangle and have Chebyshev distance ≥ min_dist".

    If no grid-cell pair satisfies the condition (grid too small), fall back to the plain upper triangle (excluding the diagonal).

    Args:
        n_h, n_w: number of grid rows and columns (4×4 in this work).
        min_dist: minimum Chebyshev distance; 2 means that pairs of a cell with itself and with its 8-neighbourhood are removed.
        device: device on which the indices are returned.

    Returns:
        (i, j): two 1-D LongTensors whose length is the number of kept grid-cell pairs (78 for 4×4 with min_dist=2),
        satisfying i < j, which can be used directly as r[:, i, j] to extract the correlation coefficients.
    """
    k = n_h * n_w
    idx = torch.arange(k, device=device)
    # Row-major index → grid coordinates (r, c)
    r = torch.div(idx, n_w, rounding_mode="floor")
    c = idx % n_w
    # Chebyshev distance max(|Δr|, |Δc|), [k, k]
    dist = torch.maximum(
        (r[:, None] - r[None, :]).abs(),
        (c[:, None] - c[None, :]).abs(),
    )
    # Upper triangle only (i < j): each pair of grid cells is counted once and self-correlation is removed
    triu = torch.triu(torch.ones(k, k, dtype=torch.bool, device=device), diagonal=1)
    if min_dist <= 0:
        mask = triu
    else:
        mask = triu & (dist >= min_dist)
        if not bool(mask.any()):
            mask = triu
    return torch.nonzero(mask, as_tuple=True)


def _pearson_matrix(feat: torch.Tensor, eps: float) -> torch.Tensor:
    """
    Compute pairwise Pearson correlation coefficients between the K vectors of length D in [N, K, D]; returns [N, K, K].

    r_ij = <x_i - mean(x_i), x_j - mean(x_j)> / (||x_i - mean(x_i)|| · ||x_j - mean(x_j)||)
    The vectors are first centred, then L2-normalised, after which a batched inner product gives the correlation matrix;
    eps prevents division by zero for constant vectors (zero norm), in which case the correlation of that vector
    with all other vectors is 0.
    """
    # Remove the mean along the feature dimension D, [N, K, D]
    centered = feat - feat.mean(dim=2, keepdim=True)
    # L2 normalisation, [N, K, D]
    normed = centered / (centered.norm(dim=2, keepdim=True) + eps)
    # [N, K, D] × [N, D, K] → [N, K, K], diagonal ≈ 1
    return torch.bmm(normed, normed.transpose(1, 2))


class FeatureRedundancyMeasure(nn.Module):
    """
    Channel + spatial redundancy measure; forward returns two scalars (c, s) and does not modify the main-path features.

    Args:
        num_patches: total number of grid cells in the spatial branch, side length = max(2, int(√num_patches)); 16 → 4×4.
        channel_pool: pooling side length of the channel branch; 16 → 16×16.
        spatial_min_dist: minimum Chebyshev distance of the grid-cell pairs used in the spatial branch; 2 = 8-neighbourhood excluded.
        eps: guard against division by zero in the normalisation.
    """

    def __init__(
        self,
        num_patches: int = 16,
        channel_pool: int = 16,
        spatial_min_dist: int = 2,
        eps: float = 1e-8,
    ):
        super().__init__()
        if not isinstance(num_patches, int) or num_patches <= 1:
            raise ValueError("num_patches must be an integer greater than 1.")
        if not isinstance(channel_pool, int) or channel_pool < 1:
            raise ValueError("channel_pool must be a positive integer.")
        if not isinstance(spatial_min_dist, int) or spatial_min_dist < 1:
            raise ValueError("spatial_min_dist must be an integer >= 1.")

        self.num_patches = num_patches
        self.channel_pool = channel_pool
        self.spatial_min_dist = spatial_min_dist
        self.eps = eps

        # Side length of the spatial grid: 16 → 4×4; if num_patches is not a perfect square it is rounded down, at least 2×2
        self.spatial_n_h = max(2, int(num_patches ** 0.5))
        self.spatial_n_w = self.spatial_n_h
        # The indices of distant grid-cell pairs depend only on the grid size, so they are precomputed once at construction;
        # registered as a non-persistent buffer: moved along with .to(device), but not written to the state_dict
        far_i, far_j = _far_triu_indices(
            self.spatial_n_h, self.spatial_n_w, spatial_min_dist
        )
        self.register_buffer("spatial_far_i", far_i, persistent=False)
        self.register_buffer("spatial_far_j", far_j, persistent=False)
        # Fallback upper-triangle indices when no far pairs exist; built once.
        if far_i.numel() == 0:
            fb_i, fb_j = torch.triu_indices(
                self.spatial_n_h * self.spatial_n_w,
                self.spatial_n_h * self.spatial_n_w,
                offset=1,
            )
            self.register_buffer("spatial_triu_i", fb_i, persistent=False)
            self.register_buffer("spatial_triu_j", fb_j, persistent=False)

    @staticmethod
    def _mean_abs_offdiag(r: torch.Tensor) -> torch.Tensor:
        """
        Equivalent to mean of |r| over the strict upper triangle of a real symmetric matrix.

        mean_{i<j} |r_ij| = mean_{i≠j} |r_ij|
        = (Σ_{i,j} |r_ij| − Σ_i |r_ii|) / (K(K−1)), then averaged over the batch.
        """
        k = r.shape[-1]
        r_abs = r.abs()
        off = r_abs.sum(dim=(1, 2)) - r_abs.diagonal(dim1=1, dim2=2).sum(dim=-1)
        return (off / (k * (k - 1))).mean()

    def _channel_redundancy(self, x: torch.Tensor) -> torch.Tensor:
        """
        Channel redundancy c (2.1.1).

        [N, C, H, W] → pooling [N, C, P, P] → [N, C, P*P] → mean of |r| over channel pairs.
        The P×P response map of each channel is flattened into a vector, pairwise Pearson correlations are computed
        between the C vectors, and |r| over the C(C-1)/2 upper-triangle pairs is averaged over the batch and the
        channel pairs; returns a 0-dim tensor.
        Pooling to a fixed P×P makes encoder stages of different resolutions comparable and reduces computation.
        """
        n, c, _, _ = x.shape
        if c < 2:
            return x.new_zeros(())
        # [N, C, H, W] → [N, C, P, P]
        pooled = F.adaptive_avg_pool2d(x, (self.channel_pool, self.channel_pool))
        # [N, C, P*P]: each row is the vector of one channel
        feat = pooled.view(n, c, -1)
        # [N, C, C]; off-diagonal mean is algebraically identical to upper-triangle mean
        r = _pearson_matrix(feat, self.eps)
        return self._mean_abs_offdiag(r)

    def _spatial_redundancy(self, x: torch.Tensor) -> torch.Tensor:
        """
        Spatial redundancy s (2.1.2).

        [N, C, H, W] → grid [N, C, n, n] → [N, n*n, C] → mean of |r| over distant grid-cell pairs.
        Average pooling is applied inside each grid cell, giving a channel-response vector of length C; pairwise
        Pearson correlations are computed between the n*n grid cells, and only grid-cell pairs with Chebyshev distance
        ≥ spatial_min_dist are counted (adjacent regions are naturally similar and are not counted as redundancy);
        returns a 0-dim tensor.
        """
        n, c, _, _ = x.shape
        n_h, n_w = self.spatial_n_h, self.spatial_n_w
        total = n_h * n_w
        # [N, C, H, W] → [N, C, n_h, n_w]
        grid = F.adaptive_avg_pool2d(x, (n_h, n_w))
        # [N, C, n*n] → [N, n*n, C]: each row is the channel-response vector of one grid cell
        feat = grid.view(n, c, total).transpose(1, 2).contiguous()
        idx_i, idx_j = self.spatial_far_i, self.spatial_far_j
        if idx_i.numel() == 0:
            idx_i, idx_j = self.spatial_triu_i, self.spatial_triu_j
        # [N, n*n, n*n]; far pairs are a subset of the upper triangle — keep gather
        r = _pearson_matrix(feat, self.eps)
        return r[:, idx_i, idx_j].abs().mean()

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: output features of one encoder stage, [N, C, H, W].

        Returns:
            (c, s): channel redundancy and spatial redundancy, both 0-dim tensors in [0, 1], differentiable.
        """
        if x.dim() != 4:
            raise ValueError(
                f"Input must be a 4D tensor (N, C, H, W), but got a {x.dim()}D tensor."
            )
        return self._channel_redundancy(x), self._spatial_redundancy(x)
