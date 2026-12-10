#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU experts on one Triton kernel pair: the forward and the whole ``gate_up`` gradient
against upstream's eager ``Inkling2LoopSoftcappedSwiGLU`` on the same inputs, at Mini's softcaps and at small ones that
saturate a tanh, over token counts off the row block and at every published intermediate width; a shape that does not
split into gate and up halves is refused; a rerun is bit-identical; and after the warm-up no width compiles a kernel."""

from types import SimpleNamespace

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.kernels import inkling2_swiglu as kernels
from halo.kernels.inkling2_swiglu import softcapped_swiglu, warm_softcapped_swiglu_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# Inkling-2-Mini's two softcaps, and one small enough on either side that the tanh saturates on a few-sigma input.
SOFTCAPS = ((30.0, 30.0), (2.0, 30.0), (30.0, 2.0))
# Token counts off every multiple of the row block, and one several tiles deep.
ROWS = (1, 37, 1000, 4096)
# The experts' published intermediate widths.
WIDTHS = (64, 768, 1536)
DTYPES = (("bf16", torch.bfloat16), ("fp32", torch.float32))
# A forward to a bf16 ulp, and a gradient, which is written at the input's dtype, to the wider band it earns.
FORWARD_TOL = {torch.bfloat16: (8e-3, 1e-6), torch.float32: (1e-5, 1e-6)}
GRAD_TOL = {torch.bfloat16: (2e-2, 1e-4), torch.float32: (1e-5, 1e-6)}
_KERNEL_FUNCTIONS = (kernels._swiglu_fwd_kernel, kernels._swiglu_bwd_kernel)


def _upstream(gate_up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    """``Inkling2LoopExperts._apply_gate``: the chunk, then upstream's eager softcapped SwiGLU on the two halves."""
    config = SimpleNamespace(mlp_gate_softcap=gate_softcap, mlp_up_softcap=up_softcap)
    return Inkling2LoopSoftcappedSwiGLU(config)(*gate_up.chunk(2, dim=-1))


def _inputs(rows: int, width: int, dtype: torch.dtype, seed: int):
    generator = torch.Generator(device=DEV).manual_seed(seed)
    gate_up = torch.randn(rows, 2 * width, generator=generator, device=DEV) * 2
    cotangent = torch.randn(rows, width, generator=generator, device=DEV)
    gate_up[0] = 0  # A row whose gate and up are both zero: an exact zero out, and an exact zero gradient.
    if rows > 1:
        gate_up[1] *= 50  # A row deep in the softcaps' saturation, where the backward's tanh terms go to zero.
    return gate_up.to(dtype), cotangent.to(dtype)


def _vjp(gate_up: torch.Tensor, gate_softcap: float, up_softcap: float, cotangent: torch.Tensor, *, fused: bool):
    """``(output, gradient of the whole projection)`` of one forward and backward, the gradient at ``gate_up``'s dtype."""
    inputs = gate_up.detach().clone().requires_grad_()
    out = softcapped_swiglu(inputs, gate_softcap, up_softcap) if fused else _upstream(inputs, gate_softcap, up_softcap)
    out.backward(cotangent.to(out.dtype))
    return out.detach(), inputs.grad


def check_matches_upstream(width: int, gate_softcap: float, up_softcap: float, dtype: torch.dtype) -> None:
    forward_rtol, forward_atol = FORWARD_TOL[dtype]
    grad_rtol, grad_atol = GRAD_TOL[dtype]
    for rows in ROWS:
        gate_up, cotangent = _inputs(rows, width, dtype, seed=rows + width + int(gate_softcap))
        want_out, want_grad = _vjp(gate_up, gate_softcap, up_softcap, cotangent, fused=False)
        got_out, got_grad = _vjp(gate_up, gate_softcap, up_softcap, cotangent, fused=True)
        assert got_grad.shape == gate_up.shape, f"{tuple(got_grad.shape)} for gate_up of {tuple(gate_up.shape)}"
        torch.testing.assert_close(got_out, want_out, rtol=forward_rtol, atol=forward_atol)
        torch.testing.assert_close(got_grad, want_grad, rtol=grad_rtol, atol=grad_atol)


def _refused(call) -> str:
    """The message of the ``ValueError`` ``call`` raises, or an assertion that it raised none."""
    try:
        call()
    except ValueError as error:
        return str(error)
    raise AssertionError("no ValueError raised")


def check_a_shape_that_does_not_split_is_refused() -> None:
    odd = torch.zeros(4, 7, device=DEV, dtype=torch.bfloat16)
    assert "no gate and up halves" in _refused(lambda: softcapped_swiglu(odd, 30.0, 30.0))
    cubed = torch.zeros(2, 2, 3, device=DEV, dtype=torch.bfloat16)
    assert "2 * intermediate" in _refused(lambda: softcapped_swiglu(cubed, 30.0, 30.0))


def check_a_rerun_is_bit_identical() -> None:
    """No atomic orders a sum, so two identical calls land on the same bits."""
    gate_up, cotangent = _inputs(1000, WIDTHS[-1], torch.bfloat16, seed=11)
    first = _vjp(gate_up, 30.0, 30.0, cotangent, fused=True)
    second = _vjp(gate_up, 30.0, 30.0, cotangent, fused=True)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True)), "a rerun rounded apart"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def check_the_warm_up_covers_every_training_call() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    for width in WIDTHS:
        warm_softcapped_swiglu_kernels(torch.device(DEV), torch.bfloat16, width)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for width in WIDTHS:
        for rows in ROWS:
            gate_up, cotangent = _inputs(rows, width, torch.bfloat16, seed=width + rows)
            _vjp(gate_up, 30.0, 30.0, cotangent, fused=True)
    log(f"  {len(WIDTHS)} widths and {len(ROWS)} row counts, {warm} binaries warmed")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


@gpu_test_main(exact_world_size=1, prefix="inkling2_swiglu", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for name, dtype in DTYPES:
        for width in WIDTHS:
            for gate_softcap, up_softcap in SOFTCAPS:
                record_check(
                    checks,
                    f"matches_upstream[{name}, {width}, {gate_softcap}/{up_softcap}]",
                    lambda w=width, g=gate_softcap, u=up_softcap, d=dtype: check_matches_upstream(w, g, u, d),
                )
    record_check(checks, "refuses_a_shape_that_does_not_split", check_a_shape_that_does_not_split_is_refused)
    record_check(checks, "repeatable", check_a_rerun_is_bit_identical)
    record_check(checks, "warm_up_covers_training_calls", check_the_warm_up_covers_every_training_call)
    return {"checks": checks}


if __name__ == "__main__":
    run()
