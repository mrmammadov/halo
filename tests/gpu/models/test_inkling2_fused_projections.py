#!/usr/bin/env python
"""Inkling 2's patched SwiGLU, output gate and short convolution modules reach their Triton kernels on the training
path and match upstream's eager math there, and fall back to upstream's own where the kernel does not apply: SwiGLU
halves that are not one packed projection, and a convolution whose weight takes a gradient."""

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling

from halo.kernels.inkling2_swiglu import softcapped_swiglu
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
DTYPE = torch.bfloat16
# A bf16 forward to an ulp, and a gradient to the wider band its bf16 rounding earns.
FORWARD_TOL = (8e-3, 1e-6)
GRAD_TOL = (2e-2, 1e-4)


def _randn(*shape: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    generator = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(*shape, generator=generator, device=DEV) * scale).to(DTYPE)


def _eager_swiglu(gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    gate, up = gate.float(), up.float()
    capped_gate = torch.tanh(gate / gate_softcap) * gate_softcap
    return (capped_gate * torch.sigmoid(gate) * (torch.tanh(up / up_softcap) * up_softcap)).to(DTYPE)


def check_swiglu_runs_the_kernel_on_a_packed_projection() -> None:
    act = modeling.Inkling2LoopSoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=30.0, mlp_up_softcap=30.0))
    gate_up = _randn(37, 2 * 768, seed=1, scale=2.0).requires_grad_()
    out = act(*gate_up.chunk(2, dim=-1))
    assert type(out.grad_fn).__name__ == "_SoftcappedSwiGLUBackward", f"ran {type(out.grad_fn).__name__}"
    assert torch.equal(out, softcapped_swiglu(gate_up.detach(), 30.0, 30.0)), "the module and the kernel differ"
    torch.testing.assert_close(
        out, _eager_swiglu(*gate_up.detach().chunk(2, dim=-1), 30.0, 30.0), rtol=8e-3, atol=1e-6
    )


def check_swiglu_falls_back_on_separate_halves() -> None:
    act = modeling.Inkling2LoopSoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=30.0, mlp_up_softcap=30.0))
    gate, up = _randn(37, 768, seed=2, scale=2.0), _randn(37, 768, seed=3, scale=2.0)
    out = act(gate.requires_grad_(), up.requires_grad_())
    assert type(out.grad_fn).__name__ != "_SoftcappedSwiGLUBackward", "separate halves ran the packed kernel"
    torch.testing.assert_close(out, _eager_swiglu(gate.detach(), up.detach(), 30.0, 30.0), rtol=8e-3, atol=1e-6)


def check_output_projection_matches_upstream_math() -> None:
    heads, head_dim, hidden = 4, 32, 256
    projection = modeling.Inkling2LoopGatedOutputProjection(SimpleNamespace(hidden_size=hidden), heads, head_dim)
    projection = projection.to(DEV, DTYPE)
    attn = _randn(2, 37, heads * head_dim, seed=4).requires_grad_()
    states = _randn(2, 37, hidden, seed=5).requires_grad_()
    cotangent = _randn(2, 37, hidden, seed=6)

    def eager(attn, states):
        gate = torch.sigmoid(projection.gate_proj(states).float())
        return projection.linear((attn.float() * gate).to(DTYPE))

    want_attn, want_states = attn.detach().clone().requires_grad_(), states.detach().clone().requires_grad_()
    want = eager(want_attn, want_states)
    want.backward(cotangent)
    got = projection(attn, states)
    got.backward(cotangent)
    torch.testing.assert_close(got, want, rtol=FORWARD_TOL[0], atol=FORWARD_TOL[1])
    torch.testing.assert_close(attn.grad, want_attn.grad, rtol=GRAD_TOL[0], atol=GRAD_TOL[1])
    torch.testing.assert_close(states.grad, want_states.grad, rtol=GRAD_TOL[0], atol=GRAD_TOL[1])
    assert any(
        type(node).__name__ == "_SigmoidGateBackward" for node, _ in got.grad_fn.next_functions if node is not None
    ), "the output projection did not run the gate kernel"


def _eager_short_conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    channels, kernel_size = weight.shape
    states = x.float().transpose(1, 2)
    out = F.conv1d(states, weight.float()[:, None, :], padding=kernel_size - 1, groups=channels)[..., : x.shape[1]]
    return ((out.transpose(1, 2) + x.float()) / math.sqrt(kernel_size + 1)).to(x.dtype)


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
    want_x = x.detach().clone().requires_grad_()
    want = _eager_short_conv(want_x, convolution.conv1d.weight.squeeze(1))
    cotangent = _randn(2, 37, 256, seed=9)
    out.backward(cotangent)
    want.backward(cotangent)
    torch.testing.assert_close(out, want, rtol=FORWARD_TOL[0], atol=FORWARD_TOL[1])
    torch.testing.assert_close(x.grad, want_x.grad, rtol=GRAD_TOL[0], atol=GRAD_TOL[1])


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
