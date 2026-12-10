"""Triton kernels for Inkling 2's gated output projection: the sigmoid of the gate logits scaling the attention output,
one forward and one backward pass over any shape read as a flat run of features, computed in fp32 and stored in the
inputs' dtypes as ``sigmoid_gate`` rounds them. No kernel takes an atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# The elements one program holds: a run of adjacent features, whatever rank the arguments carry above them. Fixed, so
# one binary serves every shape.
_BLOCK_ELEMENTS = 4096


@triton.jit
def _flat_offsets(elements, BLOCK: tl.constexpr):
    """The offsets of one program's run of elements and their mask, in int64 so a large tensor cannot wrap."""
    block = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    in_tile = cols < elements - block * BLOCK
    return block.to(tl.int64) * BLOCK + cols, in_tile


@triton.jit(do_not_specialize=["elements"])
def _sigmoid_gate_fwd_kernel(attn_ptr, gate_ptr, out_ptr, elements, BLOCK: tl.constexpr):  # fmt: skip
    # y = a * s with s = sigmoid(g), upstream's fp32 product rounded once to ``a``'s dtype.
    offsets, in_tile = _flat_offsets(elements, BLOCK)
    attn = tl.load(attn_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32)
    gate = tl.sigmoid(tl.load(gate_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32))
    tl.store(out_ptr + offsets, (attn * gate).to(out_ptr.dtype.element_ty), mask=in_tile)


@triton.jit(do_not_specialize=["elements"])
def _sigmoid_gate_bwd_kernel(
    grad_ptr, attn_ptr, gate_ptr, dattn_ptr, dgate_ptr, elements, BLOCK: tl.constexpr
):  # fmt: skip
    # da = dy * s, dg = dy * a * s * (1 - s): both from the saved inputs, each rounded once to its own input's dtype.
    offsets, in_tile = _flat_offsets(elements, BLOCK)
    grad = tl.load(grad_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32)
    attn = tl.load(attn_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32)
    gate = tl.sigmoid(tl.load(gate_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32))
    tl.store(dattn_ptr + offsets, (grad * gate).to(dattn_ptr.dtype.element_ty), mask=in_tile)
    gate_grad = grad * attn * gate * (1.0 - gate)
    tl.store(dgate_ptr + offsets, gate_grad.to(dgate_ptr.dtype.element_ty), mask=in_tile)


def _elements(attn: torch.Tensor, gate_logits: torch.Tensor) -> int:
    """The element count of a pair carrying the gate, and a ``ValueError`` when their shapes differ."""
    if tuple(attn.shape) != tuple(gate_logits.shape):
        raise ValueError(
            f"sigmoid_gate takes an attention output and gate logits of one shape, got {tuple(attn.shape)} "
            f"and {tuple(gate_logits.shape)}"
        )
    return attn.numel()


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        elements = _elements(attn, gate_logits)
        attn, gate_logits = attn.contiguous(), gate_logits.contiguous()
        out = torch.empty_like(attn)
        if elements:
            _sigmoid_gate_fwd_kernel[(triton.cdiv(elements, _BLOCK_ELEMENTS),)](
                attn, gate_logits, out, elements, BLOCK=_BLOCK_ELEMENTS
            )
        ctx.save_for_backward(attn, gate_logits)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        attn, gate_logits = ctx.saved_tensors
        elements = attn.numel()
        dattn, dgate = torch.empty_like(attn), torch.empty_like(gate_logits)
        if elements:
            _sigmoid_gate_bwd_kernel[(triton.cdiv(elements, _BLOCK_ELEMENTS),)](
                grad_out.contiguous(), attn, gate_logits, dattn, dgate, elements, BLOCK=_BLOCK_ELEMENTS
            )
        return dattn, dgate


def sigmoid_gate(attn: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """``(attn.float() * sigmoid(gate_logits.float())).to(attn.dtype)`` for two tensors of one shape, any rank,
    computed in fp32 and stored in ``attn``'s dtype."""
    _elements(attn, gate_logits)
    return _SigmoidGate.apply(attn, gate_logits)


def warm_sigmoid_gate_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the gate's forward and backward for states and logits of ``dtype``. Rank-local."""
    options = {"device": device, "dtype": dtype, "requires_grad": True}
    attn = torch.zeros(1, 1, 1, 128, **options)
    gate_logits = torch.zeros(1, 1, 1, 128, **options)
    out = sigmoid_gate(attn, gate_logits)
    torch.autograd.grad(out, (attn, gate_logits), torch.ones_like(out))
