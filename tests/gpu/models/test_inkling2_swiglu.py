#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU experts on one Triton kernel pair: the forward and the whole ``gate_up`` gradient
against an fp64 copy of upstream's eager ``Inkling2LoopSoftcappedSwiGLU``, no further from it than upstream's own
eager form loses at the same dtype, at Mini's softcaps and at small ones that saturate a tanh, over token counts off
the row block and at every published intermediate width; a shape that does not split into gate and up halves is
refused; a rerun is bit-identical; and after the warm-up no width compiles a kernel."""

import math
from types import SimpleNamespace

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.kernels import inkling2_swiglu as kernels
from halo.kernels.inkling2_swiglu import softcapped_swiglu, warm_softcapped_swiglu_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEV = "cuda"
# Inkling-2-Mini's two softcaps, and one small enough on either side that the tanh saturates on a few-sigma input.
SOFTCAPS = ((30.0, 30.0), (2.0, 30.0), (30.0, 2.0))
# Token counts off every multiple of the row block, and one several tiles deep.
ROWS = (1, 37, 1000, 4096)
# The experts' published intermediate widths.
WIDTHS = (64, 768, 1536)
DTYPES = (("bf16", torch.bfloat16), ("fp32", torch.float32))
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what upstream's own eager form loses at
# the same dtype against fp64, whichever is larger: an exact-zero stock error must not demand bit equality, and the
# floors are one bf16 ulp and a few hundred fp32 ulps for a libdevice tanh against ATen's.
FLOORS = {torch.bfloat16: 4e-3, torch.float32: 2e-5}
STOCK_ERROR_RATIO = 2.0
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


def _upstream_fp64(gate_up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    """Upstream's eager softcapped SwiGLU terms in fp64, the truth both dtype paths are measured against."""
    gate, up = gate_up.chunk(2, dim=-1)
    capped_gate = torch.tanh(gate / gate_softcap) * gate_softcap
    return capped_gate * torch.sigmoid(gate) * (torch.tanh(up / up_softcap) * up_softcap)


def _vjp(forward, gate_up: torch.Tensor, gate_softcap: float, up_softcap: float, cotangent: torch.Tensor):
    """``(output, gradient of the whole projection)`` of one forward and backward, the gradient at ``gate_up``'s
    dtype."""
    inputs = gate_up.detach().clone().requires_grad_()
    out = forward(inputs, gate_softcap, up_softcap)
    out.backward(cotangent.to(out.dtype))
    return out.detach(), inputs.grad


def _error(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    """The candidate's error against the fp64 truth; an all-zero truth admits only an all-zero candidate."""
    if reference.double().norm().item() == 0.0:
        return 0.0 if candidate.double().norm().item() == 0.0 else math.inf
    return fro_rel_err(candidate, reference)


def _bound(stock: torch.Tensor, reference: torch.Tensor, dtype: torch.dtype) -> float:
    """The error upstream's own eager form earns at ``dtype``, doubled, with a floor under it."""
    return STOCK_ERROR_RATIO * _error(stock, reference) + FLOORS[dtype]


def check_matches_upstream(width: int, gate_softcap: float, up_softcap: float, dtype: torch.dtype) -> None:
    for rows in ROWS:
        gate_up, cotangent = _inputs(rows, width, dtype, seed=rows + width + int(gate_softcap))
        want_out, want_grad = _vjp(_upstream_fp64, gate_up.double(), gate_softcap, up_softcap, cotangent.double())
        stock_out, stock_grad = _vjp(_upstream, gate_up, gate_softcap, up_softcap, cotangent)
        got_out, got_grad = _vjp(softcapped_swiglu, gate_up, gate_softcap, up_softcap, cotangent)
        assert got_grad.shape == gate_up.shape, f"{tuple(got_grad.shape)} for gate_up of {tuple(gate_up.shape)}"
        for label, got, stock, want in (
            ("output", got_out, stock_out, want_out),
            ("d_gate_up", got_grad, stock_grad, want_grad),
        ):
            error, bound = _error(got, want), _bound(stock, want, dtype)
            assert error <= bound, (
                f"{label} {rows}x{width} {dtype} {gate_softcap}/{up_softcap}: {error:.2e} against fp64, "
                f"upstream's own rounding earns {bound:.2e}"
            )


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
    first = _vjp(softcapped_swiglu, gate_up, 30.0, 30.0, cotangent)
    second = _vjp(softcapped_swiglu, gate_up, 30.0, 30.0, cotangent)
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
            _vjp(softcapped_swiglu, gate_up, 30.0, 30.0, cotangent)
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
