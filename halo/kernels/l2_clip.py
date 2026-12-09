"""Triton kernels for Inkling 2's per-head L2 clip and its learned per-head scale: one forward and one backward pass
over ``[batch, seq, heads, head_dim]``, computed in fp32 and stored in the input dtype as ``L2Clip`` and
``ScaledL2Clip`` round them. The scale's gradient sums per-tile partials with no atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# The elements one program holds: a tile of tokens of one head.
_TILE_ELEMENTS = 4096
# Upstream's ``norm + 1e-6``.
_NORM_EPS = 1e-6


def _tile(head_dim: int) -> tuple[int, int]:
    block_d = triton.next_power_of_2(head_dim)
    return max(1, _TILE_ELEMENTS // block_d), block_d


@triton.jit
def _clip_factor(h, threshold, NORM_EPS: tl.constexpr):
    """The norm, the reciprocal and the clamped factor of each row of ``h``, as upstream rounds them."""
    norm = tl.math.sqrt_rn(tl.sum(h * h, axis=1))
    reciprocal = tl.math.div_rn(tl.full(norm.shape, 1.0, tl.float32), norm + NORM_EPS)
    raw = reciprocal * threshold
    return norm, reciprocal, raw, tl.minimum(raw, 1.0, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _tile_offsets(tokens, heads, head_dim, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1)
    cols = tl.arange(0, BLOCK_D)
    in_col = cols < head_dim
    in_tile = (rows < tokens)[:, None] & in_col[None, :]
    offsets = (rows.to(tl.int64)[:, None] * heads + head) * head_dim + cols[None, :]
    return rows, head, cols, in_col, in_tile, offsets


@triton.jit(do_not_specialize=["tokens", "heads", "head_dim"])
def _clip_fwd_kernel(
    x_ptr, scale_ptr, out_ptr, tokens, heads, head_dim, threshold,
    HAS_SCALE: tl.constexpr, NORM_EPS: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
):  # fmt: skip
    rows, head, cols, in_col, in_tile, offsets = _tile_offsets(tokens, heads, head_dim, BLOCK_T, BLOCK_D)
    h = tl.load(x_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32)
    if HAS_SCALE:
        h = h * tl.load(scale_ptr + head * head_dim + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
    _, _, _, factor = _clip_factor(h, threshold, NORM_EPS)
    tl.store(out_ptr + offsets, (h * factor[:, None]).to(out_ptr.dtype.element_ty), mask=in_tile)


@triton.jit(do_not_specialize=["tokens", "heads", "head_dim"])
def _clip_bwd_kernel(
    grad_ptr, x_ptr, scale_ptr, dx_ptr, dscale_ptr, tokens, heads, head_dim, threshold,
    HAS_SCALE: tl.constexpr, SCALE_GRAD: tl.constexpr, NORM_EPS: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
):  # fmt: skip
    # h = x * s, z = h * f with f = min(threshold / (|h| + eps), 1):
    # dh = dz * f + h / |h| * d|h|, d|h| = -[f unclamped] * threshold * sum(dz * h) / (|h| + eps)^2.
    rows, head, cols, in_col, in_tile, offsets = _tile_offsets(tokens, heads, head_dim, BLOCK_T, BLOCK_D)
    x = tl.load(x_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32)
    h = x
    if HAS_SCALE:
        scale = tl.load(scale_ptr + head * head_dim + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
        h = x * scale
    norm, reciprocal, raw, factor = _clip_factor(h, threshold, NORM_EPS)
    grad = tl.load(grad_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32)
    factor_grad = tl.where(raw <= 1.0, tl.sum(grad * h, axis=1), 0.0)
    norm_grad = -(factor_grad * threshold) * (reciprocal * reciprocal)
    direction = tl.where(norm[:, None] == 0.0, 0.0, tl.math.div_rn(h, norm[:, None]))
    dh = grad * factor[:, None] + norm_grad[:, None] * direction
    dx = dh
    if HAS_SCALE:
        dx = dh * scale
    tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=in_tile)
    if SCALE_GRAD:
        partial = tl.sum(dh * x, axis=0)
        tile = tl.program_id(0).to(tl.int64)
        tl.store(dscale_ptr + (tile * heads + head) * head_dim + cols, partial, mask=in_col)


def _launch_shape(x: torch.Tensor) -> tuple[int, int, int]:
    if x.dim() != 4:
        raise ValueError(f"l2_clip takes [batch, seq, heads, head_dim] states, got shape {tuple(x.shape)}")
    batch, seq, heads, head_dim = x.shape
    return batch * seq, heads, head_dim


class _L2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, threshold: float) -> torch.Tensor:
        tokens, heads, head_dim = _launch_shape(x)
        x = x.contiguous()
        block_t, block_d = _tile(head_dim)
        out = torch.empty_like(x)
        _clip_fwd_kernel[(triton.cdiv(tokens, block_t), heads)](
            x, x, out, tokens, heads, head_dim, threshold,
            HAS_SCALE=False, NORM_EPS=_NORM_EPS, BLOCK_T=block_t, BLOCK_D=block_d,
        )  # fmt: skip
        ctx.save_for_backward(x)
        ctx.threshold = threshold
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        tokens, heads, head_dim = _launch_shape(x)
        block_t, block_d = _tile(head_dim)
        dx = torch.empty_like(x)
        _clip_bwd_kernel[(triton.cdiv(tokens, block_t), heads)](
            grad_out.contiguous(), x, x, dx, dx, tokens, heads, head_dim, ctx.threshold,
            HAS_SCALE=False, SCALE_GRAD=False, NORM_EPS=_NORM_EPS, BLOCK_T=block_t, BLOCK_D=block_d,
        )  # fmt: skip
        return dx, None


class _ScaledL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
        tokens, heads, head_dim = _launch_shape(x)
        x, scale = x.contiguous(), scale.contiguous()
        block_t, block_d = _tile(head_dim)
        out = torch.empty_like(x)
        _clip_fwd_kernel[(triton.cdiv(tokens, block_t), heads)](
            x, scale, out, tokens, heads, head_dim, threshold,
            HAS_SCALE=True, NORM_EPS=_NORM_EPS, BLOCK_T=block_t, BLOCK_D=block_d,
        )  # fmt: skip
        ctx.save_for_backward(x, scale)
        ctx.threshold = threshold
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, scale = ctx.saved_tensors
        tokens, heads, head_dim = _launch_shape(x)
        block_t, block_d = _tile(head_dim)
        tiles = triton.cdiv(tokens, block_t)
        scale_grad = ctx.needs_input_grad[1]
        dx = torch.empty_like(x)
        # Per-tile partials of the scale's gradient, summed after the kernel so no atomic orders the sum.
        partials = torch.empty((tiles, heads, head_dim), device=x.device, dtype=torch.float32)
        _clip_bwd_kernel[(tiles, heads)](
            grad_out.contiguous(), x, scale, dx, partials if scale_grad else dx, tokens, heads, head_dim,
            ctx.threshold, HAS_SCALE=True, SCALE_GRAD=scale_grad, NORM_EPS=_NORM_EPS,
            BLOCK_T=block_t, BLOCK_D=block_d,
        )  # fmt: skip
        dscale = partials.sum(0).to(scale.dtype) if scale_grad else None
        return dx, dscale, None


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """``x * min(threshold / (|x| + 1e-6), 1)`` per head vector of ``[batch, seq, heads, head_dim]`` CUDA ``x``,
    computed in fp32 and stored in ``x``'s dtype."""
    _launch_shape(x)
    return _L2Clip.apply(x, threshold)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    """``l2_clip(x * scale, threshold)`` for a ``[heads, head_dim]`` ``scale``, with the product formed in fp32 from
    the two tensors' own dtypes and the output stored in ``x``'s dtype."""
    _launch_shape(x)
    if tuple(scale.shape) != tuple(x.shape[-2:]):
        raise ValueError(f"a scale of shape {tuple(scale.shape)} for states of shape {tuple(x.shape)}")
    return _ScaledL2Clip.apply(x, scale, threshold)


def warm_l2_clip_kernels(device: torch.device, dtype: torch.dtype, head_dim: int) -> None:
    """Compile the clip's forward and backward for head vectors of ``head_dim`` in ``dtype``. Rank-local."""
    x = torch.zeros(1, 1, 1, head_dim, device=device, dtype=dtype, requires_grad=True)
    out = l2_clip(x, 1.0)
    out.backward(torch.ones_like(out))


def warm_scaled_l2_clip_kernels(device: torch.device, dtype: torch.dtype, head_dim: int) -> None:
    """Compile the scaled clip's forward and backward for head vectors of ``head_dim``, ``dtype`` states and a scale
    taking a gradient, at ``dtype`` and at fp32: a run keeps its scale in the run dtype or in fp32 masters."""
    for scale_dtype in dict.fromkeys((dtype, torch.float32)):
        x = torch.zeros(1, 1, 1, head_dim, device=device, dtype=dtype, requires_grad=True)
        scale = torch.ones(1, head_dim, device=device, dtype=scale_dtype, requires_grad=True)
        out = scaled_l2_clip(x, scale, 1.0)
        out.backward(torch.ones_like(out))
