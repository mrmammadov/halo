#!/usr/bin/env python
"""Inkling 2's patched SwiGLU, output gate and short convolution modules reach their Triton kernels on the training
path and match upstream's eager math there, no further from an fp64 copy of it than the eager form's own rounding at
the same dtype, and fall back to upstream's own where the kernel does not apply: SwiGLU halves that are not one packed
projection, and a convolution whose weight takes a gradient."""

import copy
import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling

from halo.kernels.inkling2_swiglu import softcapped_swiglu
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

DEV = "cuda"
DTYPE = torch.bfloat16
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what upstream's eager form loses against
# fp64 at ``DTYPE``, whichever is larger: an exact-zero stock error must not demand bit equality, and the floor is one
# bf16 ulp.
FLOOR = 4e-3
STOCK_ERROR_RATIO = 2.0


def _randn(*shape: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    generator = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(*shape, generator=generator, device=DEV) * scale).to(DTYPE)


def _eager_swiglu(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float, dtype: torch.dtype = DTYPE
) -> torch.Tensor:
    """Upstream's eager softcapped SwiGLU: the fp32 product rounded once to ``dtype``; fp64 operands with ``dtype``
    fp64 are the truth both dtype paths are measured against."""
    if dtype != torch.float64:
        gate, up = gate.float(), up.float()
    capped_gate = torch.tanh(gate / gate_softcap) * gate_softcap
    return (capped_gate * torch.sigmoid(gate) * (torch.tanh(up / up_softcap) * up_softcap)).to(dtype)


def _eager_projection(projection, attn: torch.Tensor, states: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Upstream's ``Inkling2LoopGatedOutputProjection``: the fp32 gate over the attention output, through ``linear``,
    rounded once to ``dtype``; an fp64 ``projection`` on fp64 operands is the truth."""
    if dtype == torch.float64:
        return projection.linear(attn * torch.sigmoid(projection.gate_proj(states)))
    gate = torch.sigmoid(projection.gate_proj(states).float())
    return projection.linear((attn.float() * gate).to(dtype))


def _eager_short_conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Upstream's ``Inkling2LoopShortConvolution``: the fp32 convolution plus the residual, over sqrt(kernel + 1),
    rounded once to ``x``'s dtype; fp64 operands are the truth."""
    channels, kernel_size = weight.shape
    if x.dtype == torch.float64:
        states, kernel, residual = x.transpose(1, 2), weight[:, None, :], x
    else:
        states, kernel, residual = x.float().transpose(1, 2), weight.float()[:, None, :], x.float()
    out = F.conv1d(states, kernel, padding=kernel_size - 1, groups=channels)[..., : x.shape[1]]
    return ((out.transpose(1, 2) + residual) / math.sqrt(kernel_size + 1)).to(x.dtype)


def _error(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    """The candidate's error against the fp64 truth; an all-zero truth admits only an all-zero candidate."""
    if reference.double().norm().item() == 0.0:
        return 0.0 if candidate.double().norm().item() == 0.0 else math.inf
    return fro_rel_err(candidate, reference)


def _assert_no_worse(label: str, candidate: torch.Tensor, stock: torch.Tensor, reference: torch.Tensor) -> None:
    """``candidate`` (the kernel) is no further from fp64 than ``STOCK_ERROR_RATIO`` times what ``stock`` (upstream's
    own eager form at ``DTYPE``) loses, plus a floor under that."""
    error, bound = _error(candidate, reference), STOCK_ERROR_RATIO * _error(stock, reference) + FLOOR
    assert error <= bound, f"{label}: {error:.2e} against fp64, upstream's own rounding earns {bound:.2e}"


def check_swiglu_runs_the_kernel_on_a_packed_projection() -> None:
    act = modeling.Inkling2LoopSoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=30.0, mlp_up_softcap=30.0))
    gate_up = _randn(37, 2 * 768, seed=1, scale=2.0).requires_grad_()
    out = act(*gate_up.chunk(2, dim=-1))
    assert type(out.grad_fn).__name__ == "_SoftcappedSwiGLUBackward", f"ran {type(out.grad_fn).__name__}"
    assert torch.equal(out, softcapped_swiglu(gate_up.detach(), 30.0, 30.0)), "the module and the kernel differ"
    gate, up = gate_up.detach().chunk(2, dim=-1)
    _assert_no_worse(
        "swiglu output",
        out,
        _eager_swiglu(gate, up, 30.0, 30.0),
        _eager_swiglu(gate.double(), up.double(), 30.0, 30.0, torch.float64),
    )


def check_swiglu_falls_back_on_separate_halves() -> None:
    act = modeling.Inkling2LoopSoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=30.0, mlp_up_softcap=30.0))
    gate, up = _randn(37, 768, seed=2, scale=2.0), _randn(37, 768, seed=3, scale=2.0)
    out = act(gate.requires_grad_(), up.requires_grad_())
    assert type(out.grad_fn).__name__ != "_SoftcappedSwiGLUBackward", "separate halves ran the packed kernel"
    gate, up = gate.detach(), up.detach()
    _assert_no_worse(
        "fallback swiglu output",
        out,
        _eager_swiglu(gate, up, 30.0, 30.0),
        _eager_swiglu(gate.double(), up.double(), 30.0, 30.0, torch.float64),
    )


def _backward_node_names(output: torch.Tensor) -> set[str]:
    """Every autograd node type behind ``output``: the linear's own view and matmul nodes sit above the gate's."""
    # Each visited node stays referenced: a node's Python wrapper is made on access, so a freed one's id() would recur.
    names, pending, visited = set(), [output.grad_fn], []
    while pending:
        node = pending.pop()
        if node is None or any(node is seen for seen in visited):
            continue
        visited.append(node)
        names.add(type(node).__name__)
        pending.extend(parent for parent, _ in node.next_functions)
    return names


def check_output_projection_matches_upstream_math() -> None:
    heads, head_dim, hidden = 4, 32, 256
    projection = modeling.Inkling2LoopGatedOutputProjection(SimpleNamespace(hidden_size=hidden), heads, head_dim)
    projection = projection.to(DEV, DTYPE)
    wide = copy.deepcopy(projection).double()
    attn = _randn(2, 37, heads * head_dim, seed=4).requires_grad_()
    states = _randn(2, 37, hidden, seed=5).requires_grad_()
    cotangent = _randn(2, 37, hidden, seed=6)

    want_attn, want_states = attn.detach().double().requires_grad_(), states.detach().double().requires_grad_()
    want = _eager_projection(wide, want_attn, want_states, torch.float64)
    want.backward(cotangent.double())
    stock_attn, stock_states = attn.detach().clone().requires_grad_(), states.detach().clone().requires_grad_()
    stock = _eager_projection(projection, stock_attn, stock_states, DTYPE)
    stock.backward(cotangent)
    got = projection(attn, states)
    got.backward(cotangent)
    _assert_no_worse("output projection output", got, stock, want)
    _assert_no_worse("output projection d_attn", attn.grad, stock_attn.grad, want_attn.grad)
    _assert_no_worse("output projection d_states", states.grad, stock_states.grad, want_states.grad)
    assert "_SigmoidGateBackward" in _backward_node_names(got), "the output projection did not run the gate kernel"


def _short_convolution(channels: int, kernel_size: int, *, frozen: bool) -> torch.nn.Module:
    convolution = modeling.Inkling2LoopShortConvolution(channels, kernel_size, layer_idx=0, conv_idx=0)
    convolution = convolution.to(DEV, DTYPE)
    with torch.no_grad():
        convolution.conv1d.weight.copy_(_randn(channels, 1, kernel_size, seed=7, scale=0.5))
    return convolution.requires_grad_(not frozen)


def check_short_convolution_runs_the_kernel_with_a_frozen_weight() -> None:
    convolution = _short_convolution(256, 4, frozen=True)
    x = _randn(2, 37, 256, seed=8).requires_grad_()
    out = convolution(x)
    assert type(out.grad_fn).__name__ == "_ShortConvBackward", f"ran {type(out.grad_fn).__name__}"
    weight = convolution.conv1d.weight.squeeze(1)
    want_x = x.detach().double().requires_grad_()
    want = _eager_short_conv(want_x, weight.double())
    cotangent = _randn(2, 37, 256, seed=9)
    out.backward(cotangent)
    want.backward(cotangent.double())
    stock_x = x.detach().clone().requires_grad_()
    stock = _eager_short_conv(stock_x, weight)
    stock.backward(cotangent)
    _assert_no_worse("short conv output", out, stock, want)
    _assert_no_worse("short conv d_x", x.grad, stock_x.grad, want_x.grad)


def check_short_convolution_falls_back_with_a_trained_weight() -> None:
    convolution = _short_convolution(256, 4, frozen=False)
    out = convolution(_randn(2, 37, 256, seed=10).requires_grad_())
    assert type(out.grad_fn).__name__ != "_ShortConvBackward", "a trained weight ran the frozen-weight kernel"
    out.sum().backward()
    assert convolution.conv1d.weight.grad is not None, "the trained weight took no gradient"


@gpu_test_main(exact_world_size=1, prefix="inkling2_fused_projections", partial_state=False)
def run(ctx) -> dict:
    torch.backends.cudnn.allow_tf32 = False
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "swiglu_kernel_on_packed_projection", check_swiglu_runs_the_kernel_on_a_packed_projection)
    record_check(checks, "swiglu_falls_back_on_separate_halves", check_swiglu_falls_back_on_separate_halves)
    record_check(checks, "output_projection_matches_upstream", check_output_projection_matches_upstream_math)
    record_check(
        checks, "short_conv_kernel_frozen_weight", check_short_convolution_runs_the_kernel_with_a_frozen_weight
    )
    record_check(
        checks, "short_conv_falls_back_trained_weight", check_short_convolution_falls_back_with_a_trained_weight
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
