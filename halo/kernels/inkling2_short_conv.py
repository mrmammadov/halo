"""Triton kernels for Inkling 2's short causal depthwise convolution: one forward and one backward pass over
``[batch, seq, channels]`` in its own layout, computed in fp32, stored in the input dtype and divided by
``sqrt(kernel_size + 1)`` as upstream rounds the division. The taps are a frozen ``[channels, kernel_size]`` weight (a
LoRA run trains no weight), so no kernel takes an atomic and a run is repeatable; a tile loads the ``kernel_size - 1``
rows above it straight from global memory rather than transposing the stack into a second layout."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# The tokens one program covers, fixed so one compile serves every row count; with the channel tile it holds a
# 4096-element fp32 accumulator, as ``l2_clip``'s tile does.
_BLOCK_TOKENS = 32
# The most channels one program covers, a power of two past ``tl.arange``.
_MAX_BLOCK_CHANNELS = 128
# The dtypes the kernels serve: fp32 inside, the input's dtype out. Any other input is refused.
_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _block_channels(channels: int) -> int:
    return min(_MAX_BLOCK_CHANNELS, triton.next_power_of_2(channels))


def _divisor(kernel_size: int) -> float:
    """Upstream's ``math.sqrt(self.conv_kernel_size + 1)``, the divisor of both passes."""
    return math.sqrt(kernel_size + 1)


@triton.jit
def _tile_offsets(tokens, channels, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    in_row = rows < tokens
    in_col = cols < channels
    in_tile = in_row[:, None] & in_col[None, :]
    offsets = rows.to(tl.int64)[:, None] * channels + cols[None, :]
    return rows, cols, in_row, in_col, offsets, in_tile


@triton.jit
def _tap(src_ptr, weight, cols, src, src_mask, channels):
    """The rows tap ``k`` reads, in fp32: each source row scaled by its channel's weight."""
    offsets = src.to(tl.int64)[:, None] * channels + cols[None, :]
    tap = tl.load(src_ptr + offsets, mask=src_mask, other=0.0).to(tl.float32)
    return tap * weight[None, :]


@triton.jit(do_not_specialize=["tokens", "seq", "channels"])
def _short_conv_fwd_kernel(
    x_ptr, w_ptr, out_ptr, tokens, seq, channels, divisor,
    KERNEL_SIZE: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):  # fmt: skip
    # y[b, t] = (x[b, t] + sum_k w[:, k] * x[b, t - (K - 1) + k]) / sqrt(K + 1), a position before the sequence's
    # first at zero: tap k reads the row K - 1 - k above its own, which this tile or the one above holds; the rows
    # above the grid's first tile are masked off rather than read from the previous batch row.
    rows, cols, in_row, in_col, offsets, in_tile = _tile_offsets(tokens, channels, BLOCK_T, BLOCK_C)
    t = rows % seq
    acc = tl.zeros([BLOCK_T, BLOCK_C], tl.float32)
    for k in tl.static_range(KERNEL_SIZE):
        shift = KERNEL_SIZE - 1 - k
        weight = tl.load(w_ptr + cols * KERNEL_SIZE + k, mask=in_col, other=0.0).to(tl.float32)
        src = rows - shift
        src_mask = (in_row & (t >= shift))[:, None] & in_col[None, :]
        acc += _tap(x_ptr, weight, cols, src, src_mask, channels)
    acc += tl.load(x_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32)
    divisor_tile = tl.zeros([BLOCK_T, BLOCK_C], tl.float32) + divisor
    tl.store(out_ptr + offsets, tl.math.div_rn(acc, divisor_tile).to(out_ptr.dtype.element_ty), mask=in_tile)


@triton.jit(do_not_specialize=["tokens", "seq", "channels"])
def _short_conv_bwd_kernel(
    grad_ptr, w_ptr, dx_ptr, tokens, seq, channels, divisor,
    KERNEL_SIZE: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):  # fmt: skip
    # The frozen weight takes no gradient, so only the states move: dx[b, t] = (dy[b, t] + sum_k w[:, k] *
    # dy[b, t + (K - 1) - k]) / sqrt(K + 1), a position past the sequence's last at zero. Tap k reads the row
    # K - 1 - k below its own, so a tile's last rows find theirs in the tile below, never in the next batch row.
    rows, cols, in_row, in_col, offsets, in_tile = _tile_offsets(tokens, channels, BLOCK_T, BLOCK_C)
    t = rows % seq
    acc = tl.zeros([BLOCK_T, BLOCK_C], tl.float32)
    for k in tl.static_range(KERNEL_SIZE):
        shift = KERNEL_SIZE - 1 - k
        weight = tl.load(w_ptr + cols * KERNEL_SIZE + k, mask=in_col, other=0.0).to(tl.float32)
        src = rows + shift
        src_mask = (in_row & (t + shift < seq))[:, None] & in_col[None, :]
        acc += _tap(grad_ptr, weight, cols, src, src_mask, channels)
    acc += tl.load(grad_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32)
    divisor_tile = tl.zeros([BLOCK_T, BLOCK_C], tl.float32) + divisor
    tl.store(dx_ptr + offsets, tl.math.div_rn(acc, divisor_tile).to(dx_ptr.dtype.element_ty), mask=in_tile)


def _launch_shape(x: torch.Tensor, weight: torch.Tensor) -> tuple[int, int, int, int]:
    """``(tokens, seq, channels, kernel_size)`` of a ``[batch, seq, channels]`` ``x`` with a ``[channels, kernel]``
    ``weight``; the calls the kernels take."""
    if x.dim() != 3:
        raise ValueError(f"short_conv takes [batch, seq, channels] states, got shape {tuple(x.shape)}")
    if weight.dim() != 2:
        raise ValueError(f"short_conv takes a [channels, kernel] weight, got shape {tuple(weight.shape)}")
    batch, seq, channels = x.shape
    if weight.shape[0] != channels:
        raise ValueError(f"a weight of shape {tuple(weight.shape)} for states of shape {tuple(x.shape)}")
    if weight.shape[1] < 1:
        raise ValueError(f"a convolution of {weight.shape[1]} taps has no output")
    return batch * seq, seq, channels, weight.shape[1]


def _launch(tokens: int, channels: int, kernel_size: int) -> tuple[tuple[int, int], int, float]:
    """The grid, channel tile and divisor one call launches with: a function of channels and taps alone, so the row
    count never recompiles."""
    block_c = _block_channels(channels)
    return (triton.cdiv(tokens, _BLOCK_TOKENS), triton.cdiv(channels, block_c)), block_c, _divisor(kernel_size)


class _ShortConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        tokens, seq, channels, kernel_size = _launch_shape(x, weight)
        x, weight = x.contiguous(), weight.contiguous()
        out = torch.empty_like(x)
        if tokens:
            grid, block_c, divisor = _launch(tokens, channels, kernel_size)
            _short_conv_fwd_kernel[grid](
                x, weight, out, tokens, seq, channels, divisor,
                KERNEL_SIZE=kernel_size, BLOCK_T=_BLOCK_TOKENS, BLOCK_C=block_c,
            )  # fmt: skip
        # The backward reads only the frozen weight, so the states are not kept.
        ctx.save_for_backward(weight)
        ctx.launch = (tokens, seq, channels, kernel_size)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (weight,) = ctx.saved_tensors
        tokens, seq, channels, kernel_size = ctx.launch
        grad_out = grad_out.contiguous()
        dx = torch.empty_like(grad_out)
        if tokens:
            grid, block_c, divisor = _launch(tokens, channels, kernel_size)
            _short_conv_bwd_kernel[grid](
                grad_out, weight, dx, tokens, seq, channels, divisor,
                KERNEL_SIZE=kernel_size, BLOCK_T=_BLOCK_TOKENS, BLOCK_C=block_c,
            )  # fmt: skip
        return dx, None


def short_conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``(conv1d(x, w, padding=K - 1)[..., :seq] + x) / sqrt(K + 1)`` over the sequence of a ``[batch, seq, channels]``
    ``x`` with a ``[channels, kernel]`` ``w``: one causal pass in ``x``'s own layout, fp32 inside, ``x``'s dtype out.
    The weight is frozen, as the run's LoRA leaves it, so one that takes a gradient is refused rather than silently
    dropped."""
    _launch_shape(x, weight)
    if x.dtype not in _KERNEL_DTYPES:
        raise ValueError(f"short_conv computes bf16, fp16 or fp32 states, got {x.dtype}")
    if weight.requires_grad:
        raise ValueError("short_conv takes a frozen weight, but this one takes a gradient")
    return _ShortConv.apply(x, weight)


def warm_short_conv_kernels(device: torch.device, dtype: torch.dtype, channels: int, kernel_size: int) -> None:
    """Compile the convolution's forward and backward for ``channels`` channels and ``kernel_size`` taps in ``dtype``,
    on one row: every tap's mask is exercised, since all but the last read above the sequence. Rank-local."""
    x = torch.zeros(1, 1, channels, device=device, dtype=dtype, requires_grad=True)
    weight = torch.ones(channels, kernel_size, device=device, dtype=dtype)
    out = short_conv(x, weight)
    out.backward(torch.ones_like(out))
