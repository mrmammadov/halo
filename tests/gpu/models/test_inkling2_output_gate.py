#!/usr/bin/env python
"""Inkling 2's gated output projection on its Triton kernels: the forward, the attention output's gradient and the gate
logits' against an fp64 copy of the eager expression, no further from it than the eager form's own rounding at the same
dtype, at bf16 and fp32, on widths both sides of the block, rows of 1, 37, 1000 and 4096, strided views and an empty
tensor; the wrapper rejects unlike shapes; and after the load-time warm-up no call compiles a kernel."""

import math

import torch

from halo.kernels import inkling2_output_gate as kernels
from halo.kernels.inkling2_output_gate import sigmoid_gate, warm_sigmoid_gate_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEV = "cuda"
# Feature counts: a tile-wide one, Mini's gated projection width and the widest of the release's attention outputs.
WIDTHS = (128, 3072, 4096)
# Rows both sides of the 4096-element block, an odd count, and one large enough to span many tiles.
LENGTHS = (1, 37, 1000, 4096)
SHAPES = tuple((2, length, width) for width in WIDTHS for length in LENGTHS)
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what the eager expression itself loses
# at the same dtype against fp64, whichever is larger: an exact-zero stock error must not demand bit equality, and the
# floors are one bf16 ulp and a few hundred fp32 ulps of a libdevice sigmoid against ATen's.
FLOORS = {torch.bfloat16: 4e-3, torch.float32: 2e-5}
STOCK_ERROR_RATIO = 2.0
_KERNEL_FUNCTIONS = (kernels._sigmoid_gate_fwd_kernel, kernels._sigmoid_gate_bwd_kernel)


def _eager(attn: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Upstream's ``(attn.float() * torch.sigmoid(gate.float())).to(attn.dtype)``: the fp32 product, rounded once."""
    return (attn.float() * torch.sigmoid(gate_logits.float())).to(attn.dtype)


def _wide(attn: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """The same expression with no fp32 cast: on fp64 inputs it is the truth both dtype paths are measured against."""
    return attn * torch.sigmoid(gate_logits)


def _inputs(shape: tuple[int, ...], dtype: torch.dtype):
    """``(attn, gate_logits, cotangent)`` at ``dtype``, with the gate's both saturated ends and a zeroed cell hit."""
    generator = torch.Generator(device=DEV).manual_seed(len(shape) * shape[-1] + shape[0])
    attn = torch.randn(shape, generator=generator, device=DEV) * 3
    gate_logits = torch.randn(shape, generator=generator, device=DEV) * 4
    cotangent = torch.randn(shape, generator=generator, device=DEV)
    gate_cells = gate_logits.view(-1)
    gate_cells[0], gate_cells[-1] = 40.0, -40.0  # sigmoid 1 and sigmoid 0: no gradient left through either.
    attn.view(-1)[0] = 0.0
    return attn.to(dtype), gate_logits.to(dtype), cotangent


def _vjp(gate, tensors, cotangent):
    """``(output, *gradients of the tensor arguments)`` of ``gate(*tensors)`` for a cotangent at the output's dtype;
    ``detach`` keeps a strided argument's strides, so the wrapper's own ``.contiguous()`` is what is measured."""
    inputs = [t.detach().requires_grad_() for t in tensors]
    out = gate(*inputs)
    out.backward(cotangent.to(out.dtype))
    return (out.detach(), *(t.grad for t in inputs))


def _error(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    """The candidate's error against the fp64 truth; an all-zero truth admits only an all-zero candidate."""
    if reference.double().norm().item() == 0.0:
        return 0.0 if candidate.double().norm().item() == 0.0 else math.inf
    return fro_rel_err(candidate, reference)


def _assert_no_worse(label: str, candidate, stock, reference, dtype: torch.dtype) -> None:
    """``candidate`` (the kernel) is no further from fp64 than ``STOCK_ERROR_RATIO`` times what ``stock`` (eager at
    ``dtype``) loses, plus a floor under that, tensor by tensor."""
    error, bound = _error(candidate, reference), STOCK_ERROR_RATIO * _error(stock, reference) + FLOORS[dtype]
    assert error <= bound, (
        f"{label} {dtype}: {error:.2e} against fp64, the eager expression's own rounding earns {bound:.2e}"
    )


def _compare(shape, dtype):
    attn, gate_logits, cotangent = _inputs(shape, dtype)
    want = _vjp(_wide, (attn.double(), gate_logits.double()), cotangent.double())
    stock = _vjp(_eager, (attn, gate_logits), cotangent)
    got = _vjp(sigmoid_gate, (attn, gate_logits), cotangent)
    for label, candidate, base, reference in zip(("output", "d_attn", "d_gate"), got, stock, want, strict=True):
        assert candidate.dtype == base.dtype, f"{label} {shape} {dtype}: {candidate.dtype} against {base.dtype}"
        _assert_no_worse(f"{label} {shape}", candidate, base, reference, dtype)


def check_matches_the_eager_expression() -> None:
    for dtype in FLOORS:
        for shape in SHAPES:
            _compare(shape, dtype)


def check_it_takes_strided_inputs() -> None:
    """The wrapper's ``.contiguous()`` reads a strided view; the values must be the ones at those strides."""
    attn, gate_logits, cotangent = _inputs((2, 37, 128), torch.bfloat16)
    attn, gate_logits = attn[..., ::2], gate_logits[..., ::2]
    assert not attn.is_contiguous() and not gate_logits.is_contiguous(), "premise: the views are strided"
    want = _vjp(_wide, (attn.double(), gate_logits.double()), cotangent[..., ::2].double())
    stock = _vjp(_eager, (attn, gate_logits), cotangent[..., ::2])
    got = _vjp(sigmoid_gate, (attn, gate_logits), cotangent[..., ::2])
    for label, candidate, base, reference in zip(("output", "d_attn", "d_gate"), got, stock, want, strict=True):
        _assert_no_worse(f"strided {label}", candidate, base, reference, torch.bfloat16)


def check_an_empty_input_runs_no_kernel() -> None:
    attn, gate_logits, _ = _inputs((2, 37, 128), torch.bfloat16)
    attn, gate_logits = attn[:0].detach().requires_grad_(), gate_logits[:0].detach().requires_grad_()
    out = sigmoid_gate(attn, gate_logits)
    assert out.shape == attn.shape and out.dtype == attn.dtype, f"{out.shape} {out.dtype}"
    out.backward(torch.ones_like(out))
    assert attn.grad.shape == attn.shape and gate_logits.grad.shape == gate_logits.shape, "empty gradients"


def check_unlike_shapes_are_refused() -> None:
    attn, gate_logits, _ = _inputs((4, 128), torch.bfloat16)
    try:
        sigmoid_gate(attn, gate_logits[:2])
    except ValueError:
        return
    raise AssertionError("a gate logits tensor of another shape was accepted")


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def check_the_warm_up_compiles_every_kernel() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    warm_sigmoid_gate_kernels(torch.device(DEV), torch.bfloat16)
    warm = _compiled_binaries()
    assert warm == len(_KERNEL_FUNCTIONS), f"the warm-up compiled {warm} binaries for {len(_KERNEL_FUNCTIONS)}"
    # A row count and a width off the block: one fixed tile, so the warmed binaries serve them.
    _compare((3, 37, 300), torch.bfloat16)
    _compare((1, 1, 128), torch.bfloat16)
    log(f"  {warm} binaries warmed")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


@gpu_test_main(exact_world_size=1, prefix="inkling2_output_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_eager", check_matches_the_eager_expression)
    record_check(checks, "strided_inputs", check_it_takes_strided_inputs)
    record_check(checks, "empty_input", check_an_empty_input_runs_no_kernel)
    record_check(checks, "unlike_shapes", check_unlike_shapes_are_refused)
    record_check(checks, "warm_up", check_the_warm_up_compiles_every_kernel)
    return {"checks": checks}


if __name__ == "__main__":
    run()
