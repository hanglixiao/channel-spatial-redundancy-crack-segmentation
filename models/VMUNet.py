# -*- coding: utf-8 -*-
"""
PyTorch + Triton implementation of VM-UNet (Ruan, Li & Xiang, 2024; Tiny variant), without depending on mamba_ssm.

Original paper:
    Ruan J., Li J., Xiang S., 2024. VM-UNet: Vision Mamba UNet for Medical Image Segmentation.
The encoder blocks of VM-UNet reuse the SS2D (2-D four-direction scan) of VMamba; inside SS2D is the selective scan of Mamba.

SS2D performs four-direction selective scans on the feature map:
  - CUDA: Triton chunked parallel scan (128 steps per chunk), forward carry_k / prefix_k / apply_k,
    backward b_local_k / b_prefix_k / b_apply_k, chained together by the custom autograd `_CudaScan`;
    triton is installed together with the Linux CUDA build of PyTorch.
  - CPU: step-by-step Python loop `_cpu_selective_scan`, same formula but very slow, only for shape checks.

Discrete recurrence of the selective scan (independent for each batch b and channel d, state dimension N = d_state):
    Δ_t = softplus(delta_t)
    h_t = exp(Δ_t * A) ⊙ h_{t-1} + Δ_t * B_t * u_t        h_t ∈ R^N
    y_t = <h_t, C_t> + D * u_t
  where A ∈ R^{dim×N} (negative, parameterized by A_log) and D ∈ R^{dim} are learnable parameters, and
  B_t, C_t ∈ R^N and Δ_t are generated from the input by linear layers ("selective" means the parameters vary with the input).

The module interface is aligned with models/SwinUNet.py (patch_embed, pos_drop, layers, layers_up,
concat_back_dim, norm, norm_up, up, refine_head, output, all tensors in BHWC);
the CS forward pass directly reuses forward_swinunet: after patch_embed + the 4 encoder layers, five redundancy supervision points in total.

Role in this project:
    One of the Baseline networks used in Section 4.3.2 of the paper, "Applicability to different
    network architectures" (registry key "vmunet", Tiny variant, patch_size=4, d_state=16). For the feature extraction
    of the CS redundancy constraint and the position of Dropout2d, see
    cor_core/models/backbone_cor_forward.py (FORWARD_REGISTRY["vmunet"] = forward_swinunet).

Input / output:
    Input  x:   [B, in_features, H, W], H and W must be divisible by patch_size * 8 (32 by default)
    Output out: [B, out_features, H, W], un-activated logits
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# Chunk length of the Triton chunked scan: the sequence is cut into chunks of length 128, serial within a chunk and parallel across chunks via prefix propagation
_CHUNK = 128


def _cpu_selective_scan(u, delta, A, B, C, D):
    """Step-by-step loop version with the same formula as the CUDA kernels, only for checking shapes on the CPU.

    Args:
        u:     input sequence [batch, dim, L]
        delta: step size before softplus [batch, dim, L] (softplus is applied inside the function)
        A:     state matrix [dim, N]
        B:     input projection [batch, N, L]
        C:     output projection [batch, N, L]
        D:     skip coefficient [dim]

    Returns:
        y: [batch, dim, L]
    """
    delta = F.softplus(delta)
    batch, dim, length = u.shape
    state = u.new_zeros(batch, dim, A.shape[1])     # h_0 = 0, [batch, dim, N]
    outputs = []
    for t in range(length):
        dt = delta[:, :, t].unsqueeze(-1)           # [batch, dim, 1]
        # h_t = exp(Δ A) h_{t-1} + Δ B_t u_t
        state = torch.exp(dt * A) * state + dt * B[:, :, t].unsqueeze(1) * u[:, :, t].unsqueeze(-1)
        # y_t = <h_t, C_t> + D u_t, [batch, dim]
        outputs.append((state * C[:, :, t].unsqueeze(1)).sum(-1) + D * u[:, :, t])
    return torch.stack(outputs, dim=-1)


def _load_kernels():
    """
    Lazily import triton and define the 6 scan kernels; the result is cached on the function attribute kernels and built only once.

    All kernels treat each (batch, dim) channel as an independent 1-D linear recurrence h_t = a_t * h_{t-1} + b_t
    (a_t = exp(Δ_t A), b_t = Δ_t B_t u_t, vectorized over the state dimension N), and exploit its linearity for chunked parallelism:
        forward:  carry_k (chunk-local quantities) -> prefix_k (serial prefix across chunks) -> apply_k (in-chunk correction and output y)
        backward: b_local_k (chunk-local adjoint) -> b_prefix_k (reverse prefix across chunks) -> b_apply_k (step-by-step gradients)
    Tensor memory layout (all contiguous):
        u / delta / y:  [batch, dim, L]
        A:              [dim, N]; D: [dim]
        B / C:          [batch, N, L]
        chunk-level intermediates Ac / Bc / Hin / bvec / G:  [nchunks, batch, dim, N]
        states at all time steps h:   [batch, dim, L, N] (written only during the backward recomputation)

    Returns:
        (carry_k, prefix_k, apply_k, b_local_k, b_prefix_k, b_apply_k)

    Raises:
        RuntimeError: triton is not installed
    """
    cached = getattr(_load_kernels, "kernels", None)
    if cached is not None:
        return cached
    try:
        import triton
        import triton.language as tl
    except ImportError as exc:
        raise RuntimeError(
            "The CUDA scan of VM-UNet requires triton (bundled with the Linux CUDA build of PyTorch). "
            "It can be installed in the current environment with: pip install triton"
        ) from exc

    # These integer arguments vary with the input; they are not specialized to avoid recompiling for every shape
    spec = ["batch", "dim", "length", "chunk"]

    # carry_k: grid (nchunks, batch*dim). For chunk c, run the in-chunk recurrence from a zero state and
    # output the chunk's "transfer coefficient" Ac = ∏ a_t and its "zero-initial end state" Bc,
    # so that the true end state of the chunk = Ac ⊙ true start state of the chunk + Bc.
    @triton.jit(do_not_specialize=spec)
    def carry_k(u_ptr, delta_ptr, A_ptr, B_ptr, Ac_ptr, Bc_ptr,
                batch, dim, length, chunk, N: tl.constexpr):
        c = tl.program_id(0)
        bd = tl.program_id(1)
        b = bd // dim
        d = bd % dim
        offs = tl.arange(0, N)
        A = tl.load(A_ptr + d * N + offs)
        p = tl.full([N], 1.0, tl.float32)       # cumulative product ∏ a_t
        h = tl.zeros([N], dtype=tl.float32)     # local state with zero initial value
        t0 = c * chunk
        for i in tl.range(chunk):
            t = t0 + i
            # Out-of-range positions in the last chunk are treated as the identity transform (a = 1, b = 0); the read address is clamped to 0 to avoid out-of-bounds access
            alive = t < length
            t_read = tl.where(alive, t, 0)
            u = tl.load(u_ptr + (b * dim + d) * length + t_read)
            delta = tl.load(delta_ptr + (b * dim + d) * length + t_read)
            Bv = tl.load(B_ptr + (b * N + offs) * length + t_read)
            dA = tl.where(alive, tl.exp(delta * A), tl.full([N], 1.0, tl.float32))
            step = tl.where(alive, delta * Bv * u, tl.zeros([N], dtype=tl.float32))
            p = p * dA
            h = dA * h + step
        base = ((c * batch + b) * dim + d) * N + offs
        tl.store(Ac_ptr + base, p)
        tl.store(Bc_ptr + base, h)

    # prefix_k: grid (batch*dim,). Serial over chunks: Hin[c] is the true state when entering chunk c,
    # H_{c+1} = Ac[c] ⊙ H_c + Bc[c], H_0 = 0.
    @triton.jit(do_not_specialize=["batch", "dim", "nchunks"])
    def prefix_k(Ac_ptr, Bc_ptr, Hin_ptr, batch, dim, nchunks, N: tl.constexpr):
        bd = tl.program_id(0)
        b = bd // dim
        d = bd % dim
        offs = tl.arange(0, N)
        H = tl.zeros([N], dtype=tl.float32)
        for c in tl.range(nchunks):
            base = ((c * batch + b) * dim + d) * N + offs
            tl.store(Hin_ptr + base, H)
            H = tl.load(Ac_ptr + base) * H + tl.load(Bc_ptr + base)

    # apply_k: grid (nchunks, batch*dim). Re-run the in-chunk recurrence of the local state h and the cumulative product p;
    # the true state is hf = h + p ⊙ Hin, and the output is y_t = <hf, C_t> + D u_t;
    # when WRITE_H is true, the full state hf at every time step is also written out (needed for backpropagation).
    @triton.jit(do_not_specialize=spec)
    def apply_k(u_ptr, delta_ptr, A_ptr, B_ptr, C_ptr, D_ptr, Hin_ptr, y_ptr, h_ptr,
                batch, dim, length, chunk, WRITE_H: tl.constexpr, N: tl.constexpr):
        c = tl.program_id(0)
        bd = tl.program_id(1)
        b = bd // dim
        d = bd % dim
        offs = tl.arange(0, N)
        A = tl.load(A_ptr + d * N + offs)
        D = tl.load(D_ptr + d)
        Hin = tl.load(Hin_ptr + ((c * batch + b) * dim + d) * N + offs)
        p = tl.full([N], 1.0, tl.float32)
        h = tl.zeros([N], dtype=tl.float32)
        t0 = c * chunk
        for i in tl.range(chunk):
            t = t0 + i
            alive = t < length
            t_read = tl.where(alive, t, 0)
            u = tl.load(u_ptr + (b * dim + d) * length + t_read)
            delta = tl.load(delta_ptr + (b * dim + d) * length + t_read)
            Bv = tl.load(B_ptr + (b * N + offs) * length + t_read)
            Cv = tl.load(C_ptr + (b * N + offs) * length + t_read)
            dA = tl.where(alive, tl.exp(delta * A), tl.full([N], 1.0, tl.float32))
            step = tl.where(alive, delta * Bv * u, tl.zeros([N], dtype=tl.float32))
            p = p * dA
            h = dA * h + step
            hf = h + p * Hin                    # add the contribution of the true chunk-start state propagated through this chunk
            y = tl.sum(hf * Cv, axis=0) + D * u
            tl.store(y_ptr + (b * dim + d) * length + t_read, y, mask=alive)
            if WRITE_H:
                store_mask = offs < tl.where(alive, N, 0)
                tl.store(h_ptr + ((b * dim + d) * length + t_read) * N + offs, hf, mask=store_mask)

    # b_local_k: grid (nchunks, batch*dim). In the backward pass the state adjoint satisfies
    # dh_t = C_t dy_t + a_{t+1} ⊙ dh_{t+1} (a linear recurrence in reverse time).
    # This kernel runs the recurrence backwards from the chunk end (assuming no gradient flows in from after the chunk), giving the local adjoint bvec[c] that this chunk passes to the end state of the previous chunk.
    @triton.jit(do_not_specialize=spec)
    def b_local_k(delta_ptr, A_ptr, C_ptr, dy_ptr, b_ptr,
                  batch, dim, length, chunk, N: tl.constexpr):
        c = tl.program_id(0)
        bd = tl.program_id(1)
        b = bd // dim
        d = bd % dim
        offs = tl.arange(0, N)
        A = tl.load(A_ptr + d * N + offs)
        dh = tl.zeros([N], dtype=tl.float32)
        t0 = c * chunk
        for i in tl.range(chunk):
            t = t0 + chunk - 1 - i              # reverse order within the chunk
            alive = t < length
            t_read = tl.where(alive, t, 0)
            delta = tl.load(delta_ptr + (b * dim + d) * length + t_read)
            Cv = tl.load(C_ptr + (b * N + offs) * length + t_read)
            dy = tl.load(dy_ptr + (b * dim + d) * length + t_read)
            dA = tl.where(alive, tl.exp(delta * A), tl.full([N], 1.0, tl.float32))
            dh_here = tl.where(alive, Cv * dy, tl.zeros([N], dtype=tl.float32)) + dh
            dh = tl.where(alive, dh_here * dA, dh)
        tl.store(b_ptr + ((c * batch + b) * dim + d) * N + offs, dh)

    # b_prefix_k: grid (batch*dim,). Serial over chunks in reverse order: G[c] is the adjoint flowing into the end state of chunk c from the chunks after it,
    # G_{c-1} = Ac[c] ⊙ G_c + bvec[c], G = 0 for the last chunk.
    @triton.jit(do_not_specialize=["batch", "dim", "nchunks"])
    def b_prefix_k(Ac_ptr, b_ptr, G_ptr, batch, dim, nchunks, N: tl.constexpr):
        bd = tl.program_id(0)
        b = bd // dim
        d = bd % dim
        offs = tl.arange(0, N)
        G = tl.zeros([N], dtype=tl.float32)
        for i in tl.range(nchunks):
            c = nchunks - 1 - i
            base = ((c * batch + b) * dim + d) * N + offs
            tl.store(G_ptr + base, G)
            G = tl.load(Ac_ptr + base) * G + tl.load(b_ptr + base)

    # b_apply_k: grid (nchunks, batch*dim). Starting from G[c], obtain the full adjoint dh_here at each time step in reverse order within the chunk,
    # and combine it with the states h_t, h_{t-1} saved in the forward pass to compute the input gradients:
    #   ∂u_t = <dh_t, Δ_t B_t> + dy_t D
    #   ∂Δ_t = <dh_t, h_{t-1} ⊙ a_t ⊙ A + B_t u_t>
    #   ∂B_t += dh_t Δ_t u_t, ∂C_t += dy_t h_t (B and C are shared over the dim dimension, so atomic_add accumulates across channels)
    #   ∂A and ∂D are first written out as per-chunk partial sums and summed back in Python
    @triton.jit(do_not_specialize=spec)
    def b_apply_k(u_ptr, delta_ptr, A_ptr, B_ptr, C_ptr, D_ptr, h_ptr, dy_ptr, G_ptr,
                  gu_ptr, gd_ptr, gA_ptr, gB_ptr, gC_ptr, gD_ptr,
                  batch, dim, length, chunk, N: tl.constexpr):
        c = tl.program_id(0)
        bd = tl.program_id(1)
        b = bd // dim
        d = bd % dim
        offs = tl.arange(0, N)
        A = tl.load(A_ptr + d * N + offs)
        D = tl.load(D_ptr + d)
        dh = tl.load(G_ptr + ((c * batch + b) * dim + d) * N + offs)
        gA_acc = tl.zeros([N], dtype=tl.float32)
        gD_acc = tl.zeros([1], dtype=tl.float32)
        t0 = c * chunk
        for i in tl.range(chunk):
            t = t0 + chunk - 1 - i
            alive = t < length
            t_read = tl.where(alive, t, 0)
            t_prev = tl.where(t > 0, t - 1, 0)
            u = tl.load(u_ptr + (b * dim + d) * length + t_read)
            delta = tl.load(delta_ptr + (b * dim + d) * length + t_read)
            Bv = tl.load(B_ptr + (b * N + offs) * length + t_read)
            Cv = tl.load(C_ptr + (b * N + offs) * length + t_read)
            dy = tl.load(dy_ptr + (b * dim + d) * length + t_read)
            h = tl.load(h_ptr + ((b * dim + d) * length + t_read) * N + offs)
            # h_{t-1}: the initial zero state when t = 0
            prev_mask = offs < tl.where((t > 0) & alive, N, 0)
            hprev = tl.load(h_ptr + ((b * dim + d) * length + t_prev) * N + offs, mask=prev_mask, other=0.0)
            dA = tl.where(alive, tl.exp(delta * A), tl.full([N], 1.0, tl.float32))
            dh_here = tl.where(alive, Cv * dy + dh, tl.zeros([N], dtype=tl.float32))
            store_mask = offs < tl.where(alive, N, 0)
            tl.store(gu_ptr + (b * dim + d) * length + t_read,
                     tl.sum(dh_here * delta * Bv, axis=0) + dy * D, mask=alive)
            tl.store(gd_ptr + (b * dim + d) * length + t_read,
                     tl.sum(dh_here * hprev * dA * A + dh_here * Bv * u, axis=0), mask=alive)
            tl.atomic_add(gB_ptr + (b * N + offs) * length + t_read, dh_here * delta * u, mask=store_mask)
            tl.atomic_add(gC_ptr + (b * N + offs) * length + t_read, dy * h, mask=store_mask)
            gA_acc += dh_here * hprev * dA * delta
            gD_acc += tl.where(alive, dy * u, 0.0)
            dh = tl.where(alive, dh_here * dA, dh)
        tl.store(gA_ptr + ((c * batch + b) * dim + d) * N + offs, gA_acc)
        tl.store(gD_ptr + (c * batch + b) * dim + d, tl.sum(gD_acc, axis=0))

    _load_kernels.kernels = (carry_k, prefix_k, apply_k, b_local_k, b_prefix_k, b_apply_k)
    return _load_kernels.kernels


def _announce_compile():
    """Print a Triton compilation notice on the first call (printed only once per process)."""
    if getattr(_announce_compile, "done", False):
        return
    print("VM-UNet: the first call needs to compile the Triton scan kernels, which takes about one or two minutes.", flush=True)
    _announce_compile.done = True


def _scan_forward(u, delta, A, B, C, D, h_out=None):
    """
    Forward pass of the CUDA chunked parallel selective scan.

    Args:
        u:      [batch, dim, L]
        delta:  step size after softplus [batch, dim, L]
        A:      [dim, N]
        B, C:   [batch, N, L]
        D:      [dim]
        h_out:  if given ([batch, dim, L, N]), the full state at every time step is also written out for the backward pass

    Returns:
        y:  [batch, dim, L]
        Ac: transfer coefficients of each chunk [nchunks, batch, dim, N] (needed by the cross-chunk prefix in the backward pass)
    """
    carry_k, prefix_k, apply_k, _, _, _ = _load_kernels()
    _announce_compile()
    batch, dim, length = u.shape
    nstate = A.shape[1]
    nchunks = (length + _CHUNK - 1) // _CHUNK
    Ac = torch.empty(nchunks, batch, dim, nstate, device=u.device, dtype=u.dtype)
    Bc = torch.empty_like(Ac)
    Hin = torch.empty_like(Ac)
    y = torch.empty_like(u)
    grid = (nchunks, batch * dim)
    carry_k[grid](u, delta, A, B, Ac, Bc, batch, dim, length, _CHUNK, nstate, num_warps=1)
    prefix_k[(batch * dim,)](Ac, Bc, Hin, batch, dim, nchunks, nstate, num_warps=1)
    # When the states need not be written, y is passed as a placeholder pointer (WRITE_H=False, the kernel does not write to it)
    h_ptr = h_out if h_out is not None else y
    apply_k[grid](
        u, delta, A, B, C, D, Hin, y, h_ptr,
        batch, dim, length, _CHUNK, h_out is not None, nstate, num_warps=1,
    )
    return y, Ac


def _scan_backward(u, delta, A, B, C, D, dy):
    """
    Backward pass of the CUDA chunked parallel selective scan.

    First re-runs the forward pass once and saves the states h at all time steps ([batch, dim, L, N]; trading computation
    for memory, they are not saved during the forward pass), then calls b_local_k / b_prefix_k / b_apply_k in turn.

    Args:
        u, delta, A, B, C, D: same as in _scan_forward (delta already passed through softplus)
        dy:                   output gradient [batch, dim, L]

    Returns:
        (gu, gd, gA, gB, gC, gD), with the same shapes as u, delta, A, B, C, D respectively;
        gd is the gradient w.r.t. delta after softplus; the gradient of softplus itself is handled by PyTorch autograd
    """
    _, _, _, b_local_k, b_prefix_k, b_apply_k = _load_kernels()
    batch, dim, length = u.shape
    nstate = A.shape[1]
    nchunks = (length + _CHUNK - 1) // _CHUNK
    h = torch.empty(batch, dim, length, nstate, device=u.device, dtype=u.dtype)
    _, Ac = _scan_forward(u, delta, A, B, C, D, h_out=h)
    bvec = torch.empty_like(Ac)
    Gfut = torch.empty_like(Ac)
    gu = torch.empty_like(u)
    gd = torch.empty_like(delta)
    gA_part = torch.empty_like(Ac)
    # gB and gC are accumulated by atomic_add and must be zero-initialized
    gB = torch.zeros_like(B)
    gC = torch.zeros_like(C)
    gD_part = torch.empty(nchunks, batch, dim, device=u.device, dtype=u.dtype)
    grid = (nchunks, batch * dim)
    b_local_k[grid](delta, A, C, dy, bvec, batch, dim, length, _CHUNK, nstate, num_warps=1)
    b_prefix_k[(batch * dim,)](Ac, bvec, Gfut, batch, dim, nchunks, nstate, num_warps=1)
    b_apply_k[grid](
        u, delta, A, B, C, D, h, dy, Gfut,
        gu, gd, gA_part, gB, gC, gD_part,
        batch, dim, length, _CHUNK, nstate, num_warps=1,
    )
    # Sum over chunks and batch: [nchunks, batch, dim, N] -> [dim, N], [nchunks, batch, dim] -> [dim]
    gA = gA_part.sum(dim=(0, 1))
    gD = gD_part.sum(dim=(0, 1))
    return gu, gd, gA, gB, gC, gD


class _CudaScan(torch.autograd.Function):
    """Wraps the Triton forward/backward scans into a differentiable autograd function (inputs must be on CUDA)."""

    @staticmethod
    def forward(ctx, u, delta, A, B, C, D):
        """Return y [batch, dim, L]; only the inputs are saved, and the states are recomputed in the backward pass."""
        u = u.contiguous()
        delta = delta.contiguous()
        A = A.contiguous()
        B = B.contiguous()
        C = C.contiguous()
        D = D.contiguous()
        y, _ = _scan_forward(u, delta, A, B, C, D)
        ctx.save_for_backward(u, delta, A, B, C, D)
        return y

    @staticmethod
    def backward(ctx, dy):
        """Return the gradients w.r.t. (u, delta, A, B, C, D)."""
        u, delta, A, B, C, D = ctx.saved_tensors
        return _scan_backward(u, delta, A, B, C, D, dy.contiguous())


def _selective_scan(u, delta, A, B, C, D):
    """
    Unified entry of the selective scan: CPU tensors use the step-by-step loop version, CUDA tensors use the Triton version.

    Args:
        u:     [batch, dim, L]
        delta: step size before softplus [batch, dim, L]
        A:     [dim, N]; B, C: [batch, N, L]; D: [dim]

    Returns:
        y: [batch, dim, L]
    """
    if not u.is_cuda:
        return _cpu_selective_scan(u, delta, A, B, C, D)
    # On the CUDA path softplus is applied outside, so that its gradient is handled automatically by autograd
    return _CudaScan.apply(u, F.softplus(delta), A, B, C, D)



class SS2D(nn.Module):
    """Four-direction selective scan. CUDA uses Triton, with the four directions stacked into one batch.

    Pipeline: Linear expansion into a feature branch and a gate branch -> depthwise convolution + SiLU on the feature branch -> four-direction
    (row-major forward/backward, column-major forward/backward) selective scans summed together -> LayerNorm -> multiplied by SiLU(gate) -> Linear projection back to dim.
    The four directions share the same x_proj / dt_proj / A_log / D parameters.

    Args:
        dim:       number of input/output channels C
        d_state:   SSM state dimension N
        ssm_ratio: internal channel expansion ratio, d_inner = dim * ssm_ratio

    Shape: [B, H, W, C] -> [B, H, W, C]
    """

    def __init__(self, dim: int, d_state: int = 16, ssm_ratio: float = 2.0):
        super().__init__()
        d_inner = int(dim * ssm_ratio)
        # Low-rank projection dimension of Δ
        dt_rank = max(1, math.ceil(d_inner / 16))
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank

        self.in_proj = nn.Linear(dim, d_inner * 2, bias=False)
        self.dwconv = nn.Conv2d(d_inner, d_inner, kernel_size=3, padding=1, groups=d_inner, bias=True)
        # Generates (low-rank representation of Δ, B, C) from the input
        self.x_proj = nn.Linear(d_inner, dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        self.out_norm = nn.LayerNorm(d_inner)
        self.out_proj = nn.Linear(d_inner, dim, bias=False)

        # A = -exp(A_log), initialized to -[1, 2, ..., N] for each channel
        a = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(d_inner))
        self._init_dt()

    def _init_dt(self) -> None:
        """
        Initialize dt_proj: the bias takes the value of the inverse of softplus, so that the initial Δ = softplus(bias) is
        log-uniformly distributed on [0.001, 0.1]; the weights are drawn from U(-0.01, 0.01).
        """
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )
        # Inverse of softplus: log(exp(dt) - 1) = dt + log(1 - exp(-dt))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
            nn.init.uniform_(self.dt_proj.weight, -0.01, 0.01)

    def _cross_scan(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, D, H, W]. The four directions are stacked into one batch and scanned at once.

        Returns:
            the four-direction scan results, aligned by spatial position and summed, [B, D, H, W]
        """
        bsz, dim, height, width = x.shape
        length = height * width
        row = x.reshape(bsz, dim, length)                                   # row-major flattening [B, D, L]
        col = x.transpose(2, 3).contiguous().reshape(bsz, dim, length)      # column-major flattening [B, D, L]
        seqs = torch.stack([row, row.flip(-1), col, col.flip(-1)], dim=0)   # [4, B, D, L]
        u = seqs.reshape(4 * bsz, dim, length).contiguous()                 # [4B, D, L]
        projected = self.x_proj(u.transpose(1, 2))                          # [4B, L, dt_rank + 2N]
        dt, b_param, c_param = torch.split(
            projected, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = self.dt_proj(dt).transpose(1, 2).contiguous()               # [4B, L, D] -> [4B, D, L]
        b_param = b_param.transpose(1, 2).contiguous()                      # [4B, N, L]
        c_param = c_param.transpose(1, 2).contiguous()                      # [4B, N, L]
        state_a = -torch.exp(self.A_log.float())                            # [D, N]
        skip_d = self.D.float()                                             # [D]
        scanned = _selective_scan(u, delta, state_a, b_param, c_param, skip_d)  # [4B, D, L]
        scanned = scanned.view(4, bsz, dim, length)
        # The backward-scan results are flipped back to forward order and added to the forward scans
        y_row = scanned[0] + scanned[1].flip(-1)
        y_col = scanned[2] + scanned[3].flip(-1)
        # The column-major result is first restored to [B, D, W, H] and then transposed back to [B, D, H, W]
        return y_row.view(bsz, dim, height, width) + y_col.view(bsz, dim, width, height).transpose(2, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> [B, H, W, C]"""
        bsz, height, width, _ = x.shape
        xz = self.in_proj(x)                            # -> [B, H, W, 2*d_inner]
        feat, gate = xz.chunk(2, dim=-1)                # each [B, H, W, d_inner]
        feat = feat.permute(0, 3, 1, 2).contiguous()    # -> [B, d_inner, H, W]
        feat = F.silu(self.dwconv(feat))
        scanned = self._cross_scan(feat)                # [B, d_inner, H, W]
        scanned = scanned.permute(0, 2, 3, 1).contiguous()  # -> [B, H, W, d_inner]
        scanned = self.out_norm(scanned) * F.silu(gate)
        return self.out_proj(scanned)                   # -> [B, H, W, C]


class VSSBlock(nn.Module):
    """
    Visual State Space Block: x = x + SS2D(LN(x)); x = x + MLP(LN(x)).

    Args:
        dim:       number of channels C
        d_state:   SSM state dimension
        ssm_ratio: internal expansion ratio of SS2D
        mlp_ratio: MLP hidden expansion ratio

    Shape: [B, H, W, C] -> [B, H, W, C]
    """
    def __init__(self, dim: int, d_state: int = 16, ssm_ratio: float = 2.0, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.ss2d = SS2D(dim, d_state=d_state, ssm_ratio=ssm_ratio)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> [B, H, W, C]"""
        x = x + self.ss2d(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    """
    Image patch embedding: a convolution with kernel = stride = patch_size, converted to BHWC and followed by LayerNorm.
    Unlike SwinUNet.PatchEmbed, the grid here follows the actual input size and does not depend on img_size.

    Shape: [B, in_chans, H, W] -> [B, H/P, W/P, embed_dim]
    """
    def __init__(self, patch_size: int = 4, in_chans: int = 3, embed_dim: int = 96):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C_in, H, W] -> [B, H/P, W/P, C]"""
        x = self.proj(x).permute(0, 2, 3, 1).contiguous()
        return self.norm(x)


class PatchMerging(nn.Module):
    """
    2x2-neighbourhood concatenation downsampling (same as Swin): [B, H, W, C] -> [B, H/2, W/2, 2C]; odd sizes are zero-padded first.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> [B, H/2, W/2, 2C]"""
        height, width = x.shape[1], x.shape[2]
        if height % 2 == 1 or width % 2 == 1:
            x = F.pad(x, (0, 0, 0, width % 2, 0, height % 2))
        x = torch.cat(
            [x[:, 0::2, 0::2, :], x[:, 1::2, 0::2, :], x[:, 0::2, 1::2, :], x[:, 1::2, 1::2, :]],
            dim=-1,
        )                                       # -> [B, H/2, W/2, 4C]
        return self.reduction(self.norm(x))     # -> [B, H/2, W/2, 2C]


class SmoothUpsample2x(nn.Module):
    """
    1x1 convolution halving the channels + bilinear 2x interpolation + two Conv3x3-BN-GELU refinements (identical to the module of the same name in SwinUNet).

    Shape: [B, H, W, C] -> [B, 2H, 2W, C/2]
    """
    def __init__(self, in_dim: int):
        super().__init__()
        out_dim = in_dim // 2
        self.proj = nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=False)
        self.refine = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> [B, 2H, 2W, C/2]"""
        x = self.proj(x.permute(0, 3, 1, 2).contiguous())   # -> [B, C/2, H, W]
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)  # -> [B, C/2, 2H, 2W]
        x = self.refine(x)
        return x.permute(0, 2, 3, 1).contiguous()


class SmoothUpsample2xKeepDim(nn.Module):
    """
    Channel-preserving bilinear 2x upsampling + convolutional refinement.

    Shape: [B, H, W, C] -> [B, 2H, 2W, C]
    """
    def __init__(self, dim: int):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> [B, 2H, 2W, C]"""
        x = x.permute(0, 3, 1, 2).contiguous()
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.refine(x)
        return x.permute(0, 2, 3, 1).contiguous()


class ProgressiveUpsample(nn.Module):
    """
    Stage-wise 2x upsampling applied `stages` times, total factor 2^stages, channels unchanged (BHWC layout).
    """
    def __init__(self, dim: int, stages: int = 2):
        super().__init__()
        self.stages = nn.ModuleList([SmoothUpsample2xKeepDim(dim) for _ in range(stages)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> [B, H*2^stages, W*2^stages, C]"""
        for stage in self.stages:
            x = stage(x)
        return x


class SkipFusionConv(nn.Module):
    """
    Skip-connection fusion: the decoder feature and the encoder feature are concatenated along the channel dimension and compressed back to C channels by two Conv3x3-BN-GELU.

    Shape: x and skip both [B, H, W, C] -> [B, H, W, C]
    """
    def __init__(self, dim: int):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """x: decoder feature [B, H, W, C]; skip: encoder feature [B, H, W, C]; returns [B, H, W, C]"""
        x = torch.cat([x, skip], dim=-1).permute(0, 3, 1, 2).contiguous()  # -> [B, 2C, H, W]
        x = self.fuse(x)                                                    # -> [B, C, H, W]
        return x.permute(0, 2, 3, 1).contiguous()


class VSSLayer(nn.Module):
    """
    One encoder stage: depth VSSBlocks, with optional downsampling at the end.

    Args:
        dim:        number of channels C
        depth:      number of VSSBlocks
        d_state:    SSM state dimension
        downsample: downsampling module class (e.g. PatchMerging); None means no downsampling

    Shape: [B, H, W, C] -> [B, H/2, W/2, 2C] with downsampling, otherwise [B, H, W, C]
    """
    def __init__(self, dim: int, depth: int, d_state: int, downsample: Optional[type]):
        super().__init__()
        self.blocks = nn.ModuleList([VSSBlock(dim, d_state=d_state) for _ in range(depth)])
        self.downsample = downsample(dim) if downsample is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """See the class description."""
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class VSSLayerUp(nn.Module):
    """
    One decoder stage: optional 2x upsampling (channels halved), followed by depth VSSBlocks.

    Args:
        dim:      number of input channels C
        depth:    number of VSSBlocks
        d_state:  SSM state dimension
        upsample: whether to upsample first; when True the VSSBlocks work on C/2 channels

    Shape: with upsample=True, [B, H, W, C] -> [B, 2H, 2W, C/2]
    """
    def __init__(self, dim: int, depth: int, d_state: int, upsample: bool):
        super().__init__()
        self.up = SmoothUpsample2x(dim) if upsample else None
        self.blocks = nn.ModuleList([VSSBlock(dim // 2 if upsample else dim, d_state=d_state) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """See the class description."""
        if self.up is not None:
            x = self.up(x)
        for blk in self.blocks:
            x = blk(x)
        return x


# Preset variants: currently only T (Tiny)
VMUNET_VARIANTS = {
    "T": {"embed_dim": 96, "depths": (2, 2, 2, 2)},
}


class VMUNet(nn.Module):
    """
    VM-UNet main network (structurally symmetric to the SwinUNet of this project, with the Swin Blocks replaced by VSSBlocks).

    Args:
        in_features:  number of input image channels
        out_features: number of output classes K
        img_size:     unused (kept for interface consistency with SwinUNet)
        patch_size:   patch side length P of PatchEmbed (should be a power of 2; the final upsampling is applied log2(P) times)
        embed_dim:    number of channels C of the first stage (then 2C, 4C, 8C)
        depths:       number of VSSBlocks of each encoder stage
        d_state:      SSM state dimension
    """
    def __init__(
        self,
        in_features: int = 3,
        out_features: int = 1,
        img_size: int = 256,
        patch_size: int = 4,
        embed_dim: int = 96,
        depths: tuple = (2, 2, 2, 2),
        d_state: int = 16,
    ):
        super().__init__()
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(patch_size, in_features, embed_dim)
        # Dropout with p=0 is the identity mapping; it only keeps the interface (pos_drop) consistent with SwinUNet
        self.pos_drop = nn.Dropout(p=0.0)

        # Encoder: channels C, 2C, 4C, 8C; every stage except the last ends with PatchMerging
        self.layers = nn.ModuleList()
        dim = embed_dim
        for i, depth in enumerate(depths):
            downsample = PatchMerging if i < self.num_layers - 1 else None
            self.layers.append(VSSLayer(dim, depth, d_state, downsample))
            if downsample is not None:
                dim *= 2

        self.norm = nn.LayerNorm(dim)
        # Decoder: input channels 8C -> 4C -> 2C, depths symmetric to the encoder
        self.layers_up = nn.ModuleList()
        self.concat_back_dim = nn.ModuleList()
        for i in range(self.num_layers - 1):
            in_dim = int(embed_dim * 2 ** (self.num_layers - 1 - i))
            self.layers_up.append(
                VSSLayerUp(in_dim, depths[self.num_layers - 2 - i], d_state, upsample=True)
            )
        # Skip fusion modules: channels 4C, 2C, used for the 2nd and later decoder stages
        for i in range(self.num_layers - 2):
            fuse_dim = int(embed_dim * 2 ** (self.num_layers - 2 - i))
            self.concat_back_dim.append(SkipFusionConv(fuse_dim))
        self.norm_up = nn.LayerNorm(embed_dim)
        self.up = ProgressiveUpsample(embed_dim, stages=int(math.log2(patch_size)))
        self.refine_head = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        self.output = nn.Conv2d(embed_dim, out_features, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: input image [B, in_features, H, W]
        Returns:
            segmentation logits [B, out_features, H, W]
        """
        # Shapes below are annotated for the default 4 stages and patch_size = 4; C = embed_dim, K = out_features
        input_size = x.shape[2:]
        x = self.pos_drop(self.patch_embed(x))      # [B, C_in, H, W] -> [B, H/4, W/4, C]
        # skips stores the input of each encoder stage in turn:
        #   [B, H/4, W/4, C], [B, H/8, W/8, 2C], [B, H/16, W/16, 4C], [B, H/32, W/32, 8C]
        skips = []
        for layer in self.layers:
            skips.append(x)
            x = layer(x)
        # Final encoder output [B, H/32, W/32, 8C]
        x = self.norm(x)
        # Decoder:
        #   i=0: [B, H/32, W/32, 8C] -> [B, H/16, W/16, 4C]
        #   i=1: fuse with skips[2] -> [B, H/8, W/8, 2C]
        #   i=2: fuse with skips[1] -> [B, H/4, W/4, C]
        for i, layer_up in enumerate(self.layers_up):
            if i == 0:
                x = layer_up(x)
            else:
                skip = skips[self.num_layers - 1 - i]
                x = self.concat_back_dim[i - 1](x, skip)
                x = layer_up(x)
        x = self.norm_up(x)
        x = self.up(x).permute(0, 3, 1, 2).contiguous()     # -> [B, C, H, W]
        x = self.output(self.refine_head(x))                # -> [B, K, H, W]
        if x.shape[2:] != input_size:
            x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
        return x


class Model(VMUNet):
    """Registry entry point. variant currently only has T (embed 96, depths 2-2-2-2).

    Args:
        in_features:  number of input channels
        out_features: number of output classes (registry default 1)
        variant:      variant key; must be in VMUNET_VARIANTS (case-sensitive)
        img_size:     passed through to VMUNet (not actually used)
        patch_size:   patch side length
        d_state:      SSM state dimension
        **kwargs:     other configuration items are ignored (not passed to VMUNet)
    """

    def __init__(
        self,
        in_features: int = 3,
        out_features: int = 1,
        variant: str = "T",
        img_size: int = 256,
        patch_size: int = 4,
        d_state: int = 16,
        **kwargs,
    ):
        if variant not in VMUNET_VARIANTS:
            raise ValueError(f"Unknown VM-UNet variant: {variant}")
        spec = VMUNET_VARIANTS[variant]
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=spec["embed_dim"],
            depths=spec["depths"],
            d_state=d_state,
        )
