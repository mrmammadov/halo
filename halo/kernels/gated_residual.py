"""Triton kernels for Flash-Next's gated residual, the per-stream RMS norm and the gated stream mix, for the weightless
RMS norm Inkling 2 runs, and for the norms and tanh-gated mix of Inkling-2-Mini's message gate, each an autograd
function. No kernel takes an atomic, so a run is repeatable, and the hidden size is a runtime argument: one compile per
dtype, stream count and tile serves every row count."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.kernels.hyper_connection import inject_streams, require_shape

# One program's columns, a power of two as ``tl.arange`` takes.
_MAX_BLOCK = 512
# Rows whose fp32 products the norm weight's gradient holds at once.
_WEIGHT_GRAD_ROWS = 4096


def _block(hidden: int) -> int:
    return min(_MAX_BLOCK, triton.next_power_of_2(hidden))


def _require_streams(features: int, streams: int) -> None:
    if streams < 1 or features < 1 or features % streams:
        raise ValueError(f"{features} features do not split into {streams} streams")


@triton.jit
def _norm_row_fwd(x_ptr, weight_ptr, out_ptr, hidden, eps, BLOCK: tl.constexpr, HAS_WEIGHT: tl.constexpr):
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + cols, mask=cols < hidden, other=0.0).to(tl.float32)
        squares += x * x
    rstd = tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        normed = tl.load(x_ptr + cols, mask=in_col, other=0.0).to(tl.float32) * rstd
        if HAS_WEIGHT:
            normed = normed * (1.0 + tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32))
        tl.store(out_ptr + cols, normed.to(out_ptr.dtype.element_ty), mask=in_col)
    return rstd


@triton.jit
def _norm_row_bwd(grad_ptr, x_ptr, weight_ptr, rstd, dx_ptr, hidden, BLOCK: tl.constexpr, HAS_WEIGHT: tl.constexpr):
    # With y = r * x * (1 + w) and r = rsqrt(mean(x^2) + eps): dx = r * dy * (1 + w) - x * r^3 * mean(dy * (1 + w) * x);
    # without a weight, (1 + w) is 1.
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            grad = grad * (1.0 + tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32))
        dot += grad * tl.load(x_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    coefficient = rstd * rstd * rstd * tl.sum(dot, axis=0) / hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            grad = grad * (1.0 + tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32))
        x = tl.load(x_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        dx = grad * rstd - x * coefficient
        tl.store(dx_ptr + cols, dx.to(dx_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _norm_fwd_kernel(
    x_ptr, weight_ptr, out_ptr, rstd_ptr, streams, hidden, eps, BLOCK: tl.constexpr, HAS_WEIGHT: tl.constexpr
):
    group = tl.program_id(0).to(tl.int64)
    base = group * hidden
    weight_base = (group % streams) * hidden
    rstd = _norm_row_fwd(x_ptr + base, weight_ptr + weight_base, out_ptr + base, hidden, eps, BLOCK, HAS_WEIGHT)
    tl.store(rstd_ptr + group, rstd)


@triton.jit
def _norm_bwd_kernel(
    grad_ptr, x_ptr, weight_ptr, rstd_ptr, dx_ptr, streams, hidden, BLOCK: tl.constexpr, HAS_WEIGHT: tl.constexpr
):
    group = tl.program_id(0).to(tl.int64)
    base = group * hidden
    weight_base = (group % streams) * hidden
    rstd = tl.load(rstd_ptr + group)
    _norm_row_bwd(
        grad_ptr + base, x_ptr + base, weight_ptr + weight_base, rstd, dx_ptr + base, hidden, BLOCK, HAS_WEIGHT
    )


# The message gate's kernels take each input's row stride unspecialized, so a contiguous row and one of the four
# stacked messages run one binary.
@triton.jit(do_not_specialize=["hidden_stride", "message_stride"])
def _gate_norm_fwd_kernel(
    hidden_ptr, message_ptr, out_ptr, rstd_ptr, hidden_stride, message_stride, width, eps, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    half = tl.program_id(1)
    out = out_ptr + (2 * row + half) * width
    if half == 0:
        rstd = _norm_row_fwd(hidden_ptr + row * hidden_stride, hidden_ptr, out, width, eps, BLOCK, False)
    else:
        rstd = _norm_row_fwd(message_ptr + row * message_stride, message_ptr, out, width, eps, BLOCK, False)
    tl.store(rstd_ptr + 2 * row + half, rstd)


@triton.jit(do_not_specialize=["hidden_stride", "message_stride"])
def _gate_norm_bwd_kernel(
    grad_ptr,
    hidden_ptr,
    message_ptr,
    rstd_ptr,
    dhidden_ptr,
    dmessage_ptr,
    hidden_stride,
    message_stride,
    width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    half = tl.program_id(1)
    grad = grad_ptr + (2 * row + half) * width
    rstd = tl.load(rstd_ptr + 2 * row + half)
    if half == 0:
        x = hidden_ptr + row * hidden_stride
        _norm_row_bwd(grad, x, x, rstd, dhidden_ptr + row * width, width, BLOCK, False)
    else:
        x = message_ptr + row * message_stride
        _norm_row_bwd(grad, x, x, rstd, dmessage_ptr + row * width, width, BLOCK, False)


@triton.jit(do_not_specialize=["hidden_stride", "message_stride"])
def _gate_mix_fwd_kernel(
    forget_ptr, gain_ptr, hidden_ptr, message_ptr, out_ptr, hidden_stride, message_stride, width, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < width
    cells = row * width + cols
    forget = tanh(tl.load(forget_ptr + cells, mask=in_col, other=0.0))
    gain = tanh(tl.load(gain_ptr + cells, mask=in_col, other=0.0))
    hidden = tl.load(hidden_ptr + row * hidden_stride + cols, mask=in_col, other=0.0)
    message = tl.load(message_ptr + row * message_stride + cols, mask=in_col, other=0.0)
    tl.store(out_ptr + cells, (1.0 - forget) * hidden + gain * message, mask=in_col)


@triton.jit(do_not_specialize=["hidden_stride", "message_stride"])
def _gate_mix_bwd_kernel(
    grad_ptr,
    forget_ptr,
    gain_ptr,
    hidden_ptr,
    message_ptr,
    dforget_ptr,
    dgain_ptr,
    dhidden_ptr,
    dmessage_ptr,
    hidden_stride,
    message_stride,
    width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < width
    cells = row * width + cols
    grad = tl.load(grad_ptr + cells, mask=in_col, other=0.0)
    forget = tanh(tl.load(forget_ptr + cells, mask=in_col, other=0.0))
    gain = tanh(tl.load(gain_ptr + cells, mask=in_col, other=0.0))
    hidden = tl.load(hidden_ptr + row * hidden_stride + cols, mask=in_col, other=0.0)
    message = tl.load(message_ptr + row * message_stride + cols, mask=in_col, other=0.0)
    tl.store(dforget_ptr + cells, -(grad * hidden) * (1.0 - forget * forget), mask=in_col)
    tl.store(dgain_ptr + cells, grad * message * (1.0 - gain * gain), mask=in_col)
    tl.store(dhidden_ptr + cells, grad * (1.0 - forget), mask=in_col)
    tl.store(dmessage_ptr + cells, grad * gain, mask=in_col)


@triton.jit
def _mix_cells(streams, hidden, S_PAD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, S_PAD)
    in_col = cols < hidden
    cells = row * streams * hidden + lane[:, None] * hidden + cols[None, :]
    return row, cols, in_col, cells, (lane[:, None] < streams) & in_col[None, :]


@triton.jit
def _mix_fwd_kernel(up_ptr, normed_ptr, mixed_ptr, streams, hidden, S_PAD: tl.constexpr, BLOCK: tl.constexpr):
    row, cols, in_col, cells, in_cell = _mix_cells(streams, hidden, S_PAD, BLOCK)
    dtype = mixed_ptr.dtype.element_ty
    # The eager form rounds the gate, the product and the mean to the streams' dtype.
    gate = tl.sigmoid(tl.load(up_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)).to(dtype).to(tl.float32)
    normed = tl.load(normed_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    product = (gate * normed).to(dtype).to(tl.float32)
    tl.store(mixed_ptr + row * hidden + cols, (tl.sum(product, axis=0) / streams).to(dtype), mask=in_col)


@triton.jit
def _mix_bwd_kernel(
    up_ptr, normed_ptr, grad_ptr, dup_ptr, dnormed_ptr, streams, hidden, S_PAD: tl.constexpr, BLOCK: tl.constexpr
):
    row, cols, in_col, cells, in_cell = _mix_cells(streams, hidden, S_PAD, BLOCK)
    dtype = dup_ptr.dtype.element_ty
    gate = tl.sigmoid(tl.load(up_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)).to(dtype).to(tl.float32)
    normed = tl.load(normed_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    product_grad = (tl.load(grad_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32) / streams).to(dtype)
    product_grad = product_grad.to(tl.float32)[None, :]
    gate_grad = (product_grad * normed).to(dtype).to(tl.float32)
    tl.store(dup_ptr + cells, (gate_grad * (1.0 - gate) * gate).to(dtype), mask=in_cell)
    tl.store(dnormed_ptr + cells, (product_grad * gate).to(dtype), mask=in_cell)


class _GroupedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, streams: int) -> torch.Tensor:
        _require_streams(weight.numel(), streams)
        require_shape(x, (x.numel() // weight.numel(), weight.numel()), "x")
        x, weight = x.contiguous(), weight.contiguous()
        hidden = weight.numel() // streams
        out = torch.empty_like(x)
        rstd = torch.empty(x.shape[0] * streams, device=x.device, dtype=torch.float32)
        _norm_fwd_kernel[(rstd.numel(),)](
            x, weight, out, rstd, streams, hidden, eps, BLOCK=_block(hidden), HAS_WEIGHT=True
        )
        ctx.save_for_backward(x, weight, rstd)
        ctx.streams = streams
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        streams = ctx.streams
        hidden = weight.numel() // streams
        grad_out = grad_out.contiguous()
        dx = torch.empty_like(x)
        _norm_bwd_kernel[(rstd.numel(),)](
            grad_out, x, weight, rstd, dx, streams, hidden, BLOCK=_block(hidden), HAS_WEIGHT=True
        )
        dweight = None
        if ctx.needs_input_grad[1]:
            dweight = torch.zeros(streams, hidden, device=x.device, dtype=torch.float32)
            for start in range(0, x.shape[0], _WEIGHT_GRAD_ROWS):
                stop = start + _WEIGHT_GRAD_ROWS
                normalized = x[start:stop].float().view(-1, streams, hidden)
                normalized = normalized * rstd[start * streams : stop * streams].view(-1, streams, 1)
                dweight += (grad_out[start:stop].float().view(-1, streams, hidden) * normalized).sum(0)
            dweight = dweight.reshape(weight.shape).to(weight.dtype)
        return dx, dweight, None, None


class _UnweightedRMSNorm(torch.autograd.Function):
    """Over the last dimension, one row per program; the weight pointer the kernels take is ``x``, never read."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        shape, hidden = x.shape, x.shape[-1]
        rows = x.reshape(-1, hidden).contiguous()
        out = torch.empty_like(rows)
        rstd = torch.empty(rows.shape[0], device=x.device, dtype=torch.float32)
        _norm_fwd_kernel[(rows.shape[0],)](
            rows, rows, out, rstd, 1, hidden, eps, BLOCK=_block(hidden), HAS_WEIGHT=False
        )
        ctx.save_for_backward(rows, rstd)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        rows, rstd = ctx.saved_tensors
        hidden = rows.shape[-1]
        grad_rows = grad_out.reshape(-1, hidden).contiguous()
        dx = torch.empty_like(rows)
        _norm_bwd_kernel[(rows.shape[0],)](
            grad_rows, rows, rows, rstd, dx, 1, hidden, BLOCK=_block(hidden), HAS_WEIGHT=False
        )
        return dx.view(ctx.shape), None


class _GateMix(torch.autograd.Function):
    """``mean_streams(sigmoid(up) * normed)`` for ``up = Linear(silu(down / N))``: the activation and ``up`` are
    recomputed backward, so the graph holds ``normed`` and ``down`` only."""

    @staticmethod
    def forward(ctx, normed: torch.Tensor, down: torch.Tensor, w_up: torch.Tensor, streams: int) -> torch.Tensor:
        _require_streams(w_up.shape[0], streams)
        require_shape(normed, (normed.numel() // w_up.shape[0], w_up.shape[0]), "normed")
        normed, down, w_up = normed.contiguous(), down.contiguous(), w_up.contiguous()
        hidden = w_up.shape[0] // streams
        up = F.linear(F.silu(down / streams), w_up)
        mixed = torch.empty(normed.shape[0], hidden, device=normed.device, dtype=normed.dtype)
        grid = (normed.shape[0], triton.cdiv(hidden, _block(hidden)))
        _mix_fwd_kernel[grid](
            up, normed, mixed, streams, hidden, S_PAD=triton.next_power_of_2(streams), BLOCK=_block(hidden)
        )
        ctx.save_for_backward(normed, down, w_up)
        ctx.streams = streams
        return mixed

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        normed, down, w_up = ctx.saved_tensors
        streams = ctx.streams
        hidden = w_up.shape[0] // streams
        scaled = down / streams
        activation = F.silu(scaled)
        up = F.linear(activation, w_up)
        dup, dnormed = torch.empty_like(up), torch.empty_like(normed)
        grid = (normed.shape[0], triton.cdiv(hidden, _block(hidden)))
        _mix_bwd_kernel[grid](
            up, normed, grad_out.contiguous(), dup, dnormed, streams, hidden,
            S_PAD=triton.next_power_of_2(streams), BLOCK=_block(hidden),
        )  # fmt: skip
        ddown = dw_up = None
        if ctx.needs_input_grad[1]:
            ddown = torch.ops.aten.silu_backward(dup @ w_up, scaled) / streams
        if ctx.needs_input_grad[2]:
            dw_up = dup.t() @ activation
        return dnormed, ddown, dw_up, None


def _reject_unlike_gate_inputs(*tensors: torch.Tensor) -> None:
    if any(t.shape != tensors[0].shape or t.dtype != torch.float32 for t in tensors):
        raise ValueError(
            "The message gate kernels take fp32 inputs of one shape, got "
            + ", ".join(f"{t.dtype} {tuple(t.shape)}" for t in tensors)
        )


def _gate_rows(x: torch.Tensor) -> torch.Tensor:
    """``x`` as ``[rows, width]``, a view where one row stride reaches every row."""
    rows = x.reshape(-1, x.shape[-1])
    return rows if rows.stride(-1) == 1 else rows.contiguous()


class _MessageGateNorms(torch.autograd.Function):
    """One program per row and half of the concatenation; the weight pointer the row helpers take is never read."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
        _reject_unlike_gate_inputs(hidden, message)
        hidden_rows, message_rows = _gate_rows(hidden), _gate_rows(message)
        rows, width = hidden_rows.shape
        out = torch.empty(rows, 2 * width, device=hidden.device, dtype=dtype)
        rstd = torch.empty(rows, 2, device=hidden.device, dtype=torch.float32)
        _gate_norm_fwd_kernel[(rows, 2)](
            hidden_rows, message_rows, out, rstd, hidden_rows.stride(0), message_rows.stride(0), width, eps,
            BLOCK=_block(width),
        )  # fmt: skip
        ctx.save_for_backward(hidden_rows, message_rows, rstd)
        ctx.shape = hidden.shape
        return out.view(*hidden.shape[:-1], 2 * width)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        hidden_rows, message_rows, rstd = ctx.saved_tensors
        rows, width = hidden_rows.shape
        dhidden = torch.empty(rows, width, device=rstd.device, dtype=torch.float32)
        dmessage = torch.empty_like(dhidden)
        _gate_norm_bwd_kernel[(rows, 2)](
            grad_out.reshape(rows, 2 * width).contiguous(), hidden_rows, message_rows, rstd, dhidden, dmessage,
            hidden_rows.stride(0), message_rows.stride(0), width, BLOCK=_block(width),
        )  # fmt: skip
        return dhidden.view(ctx.shape), dmessage.view(ctx.shape), None, None


class _MessageGateMix(torch.autograd.Function):
    """The graph holds the gates' pre-activations, whose tanh both directions recompute."""

    @staticmethod
    def forward(
        ctx, forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor
    ) -> torch.Tensor:
        _reject_unlike_gate_inputs(forget, gain, hidden, message)
        hidden_rows, message_rows = _gate_rows(hidden), _gate_rows(message)
        rows, width = hidden_rows.shape
        forget, gain = forget.reshape(rows, width).contiguous(), gain.reshape(rows, width).contiguous()
        out = torch.empty(rows, width, device=hidden.device, dtype=torch.float32)
        _gate_mix_fwd_kernel[(rows, triton.cdiv(width, _block(width)))](
            forget, gain, hidden_rows, message_rows, out, hidden_rows.stride(0), message_rows.stride(0), width,
            BLOCK=_block(width),
        )  # fmt: skip
        ctx.save_for_backward(forget, gain, hidden_rows, message_rows)
        ctx.shape = hidden.shape
        return out.view(ctx.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        forget, gain, hidden_rows, message_rows = ctx.saved_tensors
        rows, width = hidden_rows.shape
        grads = [torch.empty_like(forget) for _ in range(4)]
        _gate_mix_bwd_kernel[(rows, triton.cdiv(width, _block(width)))](
            grad_out.reshape(rows, width).contiguous(), forget, gain, hidden_rows, message_rows, *grads,
            hidden_rows.stride(0), message_rows.stride(0), width, BLOCK=_block(width),
        )  # fmt: skip
        return tuple(grad.view(ctx.shape) for grad in grads)


def grouped_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, streams: int) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) * (1 + weight)`` per group of ``weight.numel() / streams`` features, for ``[rows,
    streams * hidden]`` ``x`` and a ``[streams * hidden]`` ``weight``, computed in fp32 and stored in ``x``'s dtype."""
    return _GroupedRMSNorm.apply(x, weight, eps, streams)


def unweighted_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps)`` over the last dimension, computed in fp32 and stored in ``x``'s dtype."""
    return _UnweightedRMSNorm.apply(x, eps)


def gate_mix(normed: torch.Tensor, down: torch.Tensor, w_up: torch.Tensor, streams: int) -> torch.Tensor:
    """``(sigmoid(F.linear(silu(down / streams), w_up)) * normed).view(rows, streams, hidden).mean(-2)`` for ``[rows,
    streams * hidden]`` ``normed``, ``[rows, rank]`` ``down`` and a ``[streams * hidden, rank]`` ``w_up``; the roundings
    to the streams' dtype are the eager form's."""
    return _GateMix.apply(normed, down, w_up, streams)


def message_gate_norms(hidden: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """``cat([norm(hidden), norm(message)], -1).to(dtype)``, ``norm`` the weightless RMS norm over the last dimension in
    fp32, for fp32 ``hidden`` and ``message`` of one shape, read in place when one stride reaches every row; raises
    ``ValueError`` on other inputs."""
    return _MessageGateNorms.apply(hidden, message, eps, dtype)


def message_gate_mix(
    forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget)) * hidden + tanh(gain) * message`` for fp32 inputs of one shape; raises ``ValueError`` on
    others."""
    return _MessageGateMix.apply(forget, gain, hidden, message)


def warm_gated_residual_kernels(
    device: torch.device,
    dtype: torch.dtype,
    norm_weight_dtype: torch.dtype,
    streams: int,
    hidden: int,
    eps: float,
    rank: int,
) -> None:
    """Compile every kernel of the gated residual and the injection for one row, forward and backward, for a norm
    ``eps`` and a mix projection of ``rank`` features. Rank-local."""
    options = {"device": device, "requires_grad": True}
    width = streams * hidden
    x = torch.zeros(1, width, dtype=dtype, **options)
    norm_weight = torch.zeros(width, dtype=norm_weight_dtype, **options)
    down = torch.zeros(1, rank, dtype=dtype, **options)
    w_up = torch.zeros(width, rank, dtype=dtype, **options)
    gate = torch.zeros(1, streams, dtype=dtype, **options)
    mixed = gate_mix(grouped_rms_norm(x, norm_weight, eps, streams), down, w_up, streams)
    out = inject_streams(mixed, x.view(1, streams, hidden), gate)
    torch.autograd.grad(out, (x, norm_weight, down, w_up, gate), torch.ones_like(out))


def warm_unweighted_rms_norm_kernels(device: torch.device, dtype: torch.dtype, hidden: int) -> None:
    """Compile the weightless norm's forward and backward for rows of ``hidden`` features in ``dtype``. Rank-local."""
    x = torch.zeros(1, hidden, device=device, dtype=dtype, requires_grad=True)
    out = unweighted_rms_norm(x, 1e-6)
    torch.autograd.grad(out, x, torch.ones_like(out))


def warm_message_gate_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the message gate's norms and mix, forward and backward, for ``width`` features, the norms stored in
    ``dtype``, against each of four stacked messages as Inkling-2-Mini reads them. Rank-local."""
    options = {"device": device, "dtype": torch.float32, "requires_grad": True}
    hidden = torch.zeros(1, width, **options)
    messages = torch.zeros(1, 4, width, **options)
    forget = torch.zeros(1, width, **options)
    gain = torch.zeros(1, width, **options)
    for message in messages.unbind(-2):
        normed = message_gate_norms(hidden, message, 1e-6, dtype)
        mixed = message_gate_mix(forget, gain, hidden, message)
        cotangents = (torch.ones_like(normed), torch.ones_like(mixed))
        torch.autograd.grad((normed, mixed), (hidden, messages, forget, gain), cotangents)
