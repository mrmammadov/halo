"""Triton kernels for Inkling 2's softcapped SwiGLU: one forward and one backward pass over the experts' fused
``[rows, 2 * intermediate]`` gate_up projection, computed in fp32 and stored in the input dtype as
``Inkling2LoopSoftcappedSwiGLU`` rounds it. The backward writes the whole projection's gradient in one pass, so neither
side of the activation is copied, and no kernel takes an atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

# The elements one program holds: a tile of tokens over a tile of the intermediate width.
_TILE_ELEMENTS = 4096
# One program's intermediate columns, a power of two as ``tl.arange`` takes.
_MAX_BLOCK_I = 2048


def _tile(intermediate: int) -> tuple[int, int]:
    block_i = min(_MAX_BLOCK_I, triton.next_power_of_2(intermediate))
    return max(1, _TILE_ELEMENTS // block_i), block_i


@triton.jit
def _softcap_terms(gate, up, gate_softcap, up_softcap):
    """``gate_softcap * tanh(gate / gate_softcap)`` and the same for ``up``, the two tanhs the backward reuses, and the
    sigmoid, which sees the raw gate as upstream's does."""
    gate_tanh = tanh(tl.math.div_rn(gate, gate_softcap))
    up_tanh = tanh(tl.math.div_rn(up, up_softcap))
    sigmoid = tl.sigmoid(gate)
    return gate_tanh, up_tanh, sigmoid, gate_tanh * gate_softcap, up_tanh * up_softcap


@triton.jit
def _tile_offsets(tokens, intermediate, BLOCK_S: tl.constexpr, BLOCK_I: tl.constexpr):
    """The rows and gate columns of one program, its mask, and its offsets into the ``[rows, 2 * intermediate]``
    projection and into the ``[rows, intermediate]`` output."""
    rows = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
    cols = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
    in_tile = (rows < tokens)[:, None] & (cols < intermediate)[None, :]
    gate_up_offsets = rows.to(tl.int64)[:, None] * (2 * intermediate) + cols[None, :]
    out_offsets = rows.to(tl.int64)[:, None] * intermediate + cols[None, :]
    return in_tile, gate_up_offsets, out_offsets


@triton.jit(do_not_specialize=["tokens", "intermediate"])
def _swiglu_fwd_kernel(
    gate_up_ptr, out_ptr, tokens, intermediate, gate_softcap, up_softcap,
    BLOCK_S: tl.constexpr, BLOCK_I: tl.constexpr,
):  # fmt: skip
    # out = cg*tanh(g/cg) * sigmoid(g) * cu*tanh(u/cu), upstream's left-to-right product of the three factors.
    in_tile, gate_up_offsets, out_offsets = _tile_offsets(tokens, intermediate, BLOCK_S, BLOCK_I)
    gate = tl.load(gate_up_ptr + gate_up_offsets, mask=in_tile, other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + gate_up_offsets + intermediate, mask=in_tile, other=0.0).to(tl.float32)
    _, _, sigmoid, gate_factor, up_factor = _softcap_terms(gate, up, gate_softcap, up_softcap)
    tl.store(out_ptr + out_offsets, (gate_factor * sigmoid * up_factor).to(out_ptr.dtype.element_ty), mask=in_tile)


@triton.jit(do_not_specialize=["tokens", "intermediate"])
def _swiglu_bwd_kernel(
    grad_ptr, gate_up_ptr, dgate_up_ptr, tokens, intermediate, gate_softcap, up_softcap,
    BLOCK_S: tl.constexpr, BLOCK_I: tl.constexpr,
):  # fmt: skip
    # With tg = tanh(g/cg), tu = tanh(u/cu), A = cg*tg, B = cu*tu and s = sigmoid(g):
    # out = A * s * B, so d/dg(A*s) = (1 - tg^2) * s + A * s * (1 - s), and d/du(B) = 1 - tu^2.
    in_tile, gate_up_offsets, out_offsets = _tile_offsets(tokens, intermediate, BLOCK_S, BLOCK_I)
    gate = tl.load(gate_up_ptr + gate_up_offsets, mask=in_tile, other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + gate_up_offsets + intermediate, mask=in_tile, other=0.0).to(tl.float32)
    grad = tl.load(grad_ptr + out_offsets, mask=in_tile, other=0.0).to(tl.float32)
    gate_tanh, up_tanh, sigmoid, gate_factor, up_factor = _softcap_terms(gate, up, gate_softcap, up_softcap)
    dgate = grad * up_factor * ((1.0 - gate_tanh * gate_tanh) * sigmoid + gate_factor * sigmoid * (1.0 - sigmoid))
    dup = grad * gate_factor * sigmoid * (1.0 - up_tanh * up_tanh)
    tl.store(dgate_up_ptr + gate_up_offsets, dgate.to(dgate_up_ptr.dtype.element_ty), mask=in_tile)
    tl.store(dgate_up_ptr + gate_up_offsets + intermediate, dup.to(dgate_up_ptr.dtype.element_ty), mask=in_tile)


def _launch_shape(gate_up: torch.Tensor) -> tuple[int, int]:
    if gate_up.dim() != 2:
        raise ValueError(f"softcapped_swiglu takes [rows, 2 * intermediate] gate_up, got {tuple(gate_up.shape)}")
    tokens, doubled = gate_up.shape
    if doubled % 2:
        raise ValueError(f"a gate_up projection of {doubled} features has no gate and up halves of one width")
    return tokens, doubled // 2


class _SoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
        tokens, intermediate = _launch_shape(gate_up)
        gate_up = gate_up.contiguous()
        block_s, block_i = _tile(intermediate)
        out = torch.empty(tokens, intermediate, device=gate_up.device, dtype=gate_up.dtype)
        _swiglu_fwd_kernel[(triton.cdiv(tokens, block_s), triton.cdiv(intermediate, block_i))](
            gate_up, out, tokens, intermediate, gate_softcap, up_softcap,
            BLOCK_S=block_s, BLOCK_I=block_i,
        )  # fmt: skip
        ctx.save_for_backward(gate_up)
        ctx.gate_softcap, ctx.up_softcap = gate_softcap, up_softcap
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (gate_up,) = ctx.saved_tensors
        tokens, intermediate = _launch_shape(gate_up)
        block_s, block_i = _tile(intermediate)
        dgate_up = torch.empty_like(gate_up)
        _swiglu_bwd_kernel[(triton.cdiv(tokens, block_s), triton.cdiv(intermediate, block_i))](
            grad_out.contiguous(), gate_up, dgate_up, tokens, intermediate, ctx.gate_softcap, ctx.up_softcap,
            BLOCK_S=block_s, BLOCK_I=block_i,
        )  # fmt: skip
        return dgate_up, None, None


def softcapped_swiglu(gate_up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    """``gate_softcap * tanh(gate / gate_softcap) * sigmoid(gate) * up_softcap * tanh(up / up_softcap)`` for the gate
    of a ``[rows, 2 * intermediate]`` ``gate_up`` projection's first half and the up of its second, computed in fp32
    and stored in ``gate_up``'s dtype."""
    _launch_shape(gate_up)
    return _SoftcappedSwiGLU.apply(gate_up, gate_softcap, up_softcap)


def warm_softcapped_swiglu_kernels(device: torch.device, dtype: torch.dtype, intermediate: int) -> None:
    """Compile the softcapped SwiGLU's forward and backward for an intermediate width of ``intermediate`` in ``dtype``.
    Rank-local."""
    gate_up = torch.zeros(1, 2 * intermediate, device=device, dtype=dtype, requires_grad=True)
    out = softcapped_swiglu(gate_up, 30.0, 30.0)
    torch.autograd.grad(out, gate_up, torch.ones_like(out))
