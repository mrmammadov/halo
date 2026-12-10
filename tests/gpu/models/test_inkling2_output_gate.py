#!/usr/bin/env python
"""Inkling 2's gated output projection on its Triton kernels: the forward, the attention output's gradient and the gate
logits' against the eager expression autograd differentiates, at bf16 and fp32, on widths both sides of the block, rows
of 1, 37, 1000 and 4096, strided views and an empty tensor; the wrapper rejects unlike shapes; and after the load-time
warm-up no call compiles a kernel."""

import torch

from halo.kernels import inkling2_output_gate as kernels
from halo.kernels.inkling2_output_gate import sigmoid_gate, warm_sigmoid_gate_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# Feature counts: a tile-wide one, Mini's gated projection width and the widest of the release's attention outputs.
WIDTHS = (128, 3072, 4096)
# Rows both sides of the 4096-element block, an odd count, and one large enough to span many tiles.
LENGTHS = (1, 37, 1000, 4096)
SHAPES = tuple((2, length, width) for width in WIDTHS for length in LENGTHS)
# Forward: within one bf16 ulp of the eager expression at the same dtype, and near-exact in fp32. Gradients: as the
# eager form's own rounding allows.
FORWARD_TOLERANCES = {torch.bfloat16: (8e-3, 1e-6), torch.float32: (1e-5, 1e-6)}
GRADIENT_TOLERANCES = {torch.bfloat16: (2e-2, 1e-4), torch.float32: (1e-5, 1e-6)}
_KERNEL_FUNCTIONS = (kernels._sigmoid_gate_fwd_kernel, kernels._sigmoid_gate_bwd_kernel)


def _eager(attn: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Upstream's ``(attn.float() * torch.sigmoid(gate.float())).to(attn.dtype)``: the fp32 product, rounded once."""
    return (attn.float() * torch.sigmoid(gate_logits.float())).to(attn.dtype)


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


def _compare(shape, dtype):
    attn, gate_logits, cotangent = _inputs(shape, dtype)
    want = _vjp(_eager, (attn, gate_logits), cotangent)
    got = _vjp(sigmoid_gate, (attn, gate_logits), cotangent)
    tolerances = [FORWARD_TOLERANCES[dtype], GRADIENT_TOLERANCES[dtype], GRADIENT_TOLERANCES[dtype]]
    for label, candidate, reference, (rtol, atol) in zip(
        ("output", "d_attn", "d_gate"), got, want, tolerances, strict=True
    ):
        assert candidate.dtype == reference.dtype, (
            f"{label} {shape} {dtype}: {candidate.dtype} against {reference.dtype}"
        )
        torch.testing.assert_close(candidate, reference, rtol=rtol, atol=atol, msg=f"{label} {shape} {dtype}")


def check_matches_the_eager_expression() -> None:
    for dtype in FORWARD_TOLERANCES:
        for shape in SHAPES:
            _compare(shape, dtype)


def check_it_takes_strided_inputs() -> None:
    """The wrapper's ``.contiguous()`` reads a strided view; the values must be the ones at those strides."""
    attn, gate_logits, cotangent = _inputs((2, 37, 128), torch.bfloat16)
    attn, gate_logits = attn[..., ::2], gate_logits[..., ::2]
    assert not attn.is_contiguous() and not gate_logits.is_contiguous(), "premise: the views are strided"
    want = _vjp(_eager, (attn, gate_logits), cotangent[..., ::2])
    got = _vjp(sigmoid_gate, (attn, gate_logits), cotangent[..., ::2])
    for candidate, reference in zip(got, want, strict=True):
        torch.testing.assert_close(candidate, reference, rtol=8e-3, atol=1e-6)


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
