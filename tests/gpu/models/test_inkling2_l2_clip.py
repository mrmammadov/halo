#!/usr/bin/env python
"""Inkling 2's per-head L2 clip and its scaled form on their Triton kernels: forward, the states' gradient and the
scale's against an fp64 copy of upstream's form, no further from it than upstream's own at the same dtype; the patched
modules run the kernel on CUDA only; and after the load-time warm-up no call compiles a kernel.
"""

from unittest import mock

import torch

from halo.kernels import l2_clip as kernels
from halo.kernels.l2_clip import l2_clip, scaled_l2_clip
from halo.models import kernel_warmups
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_l2_clips
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
EPS = 1e-6
THRESHOLD = 4.0
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what upstream's form loses at the same
# dtype against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed clip must miss the same bound by.
CONTROL_MARGIN = 10.0
# Head widths both sides of the 32-wide tile of the release's q/k heads, the relative bias's narrow rows, a width off
# a power of two, and a head of one feature.
SHAPES = ((2, 19, 5, 32), (1, 7, 2, 64), (3, 40, 3, 96), (4, 1, 8, 128), (2, 5, 2, 1))
LENGTH = 48
_KERNEL_FUNCTIONS = (kernels._clip_fwd_kernel, kernels._clip_bwd_kernel)


def _clip(h: torch.Tensor, threshold: float) -> torch.Tensor:
    """Upstream's ``h * (threshold / (|h| + 1e-6)).clamp(max=1)`` over the last dimension, as both families copy it."""
    norm = torch.linalg.vector_norm(h, dim=-1, keepdim=True)
    return h * (threshold / (norm + EPS)).clamp(max=1.0)


def _upstream_l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """``Inkling2L2Clip.forward``: the fp32 clip, stored in the input dtype."""
    dtype = x.dtype
    return _clip(x.float() if dtype != torch.float64 else x, threshold).to(dtype)


def _upstream_scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    """``Inkling2ScaledL2Clip.forward``: the fp32 product with the scale, then the clip."""
    dtype = x.dtype
    h = x * scale if dtype == torch.float64 else x.float() * scale.float()
    return _clip(h, threshold).to(dtype)


def _vjp(clip, tensors, cotangent):
    """``(output, *gradients of the tensor arguments)`` of ``clip(*tensors)`` for a cotangent at the output's dtype."""
    inputs = [t.detach().clone().requires_grad_() if isinstance(t, torch.Tensor) else t for t in tensors]
    out = clip(*inputs)
    out.backward(cotangent.to(out.dtype))
    return (out.detach(), *(t.grad for t in inputs if isinstance(t, torch.Tensor)))


def _inputs(shape: tuple[int, ...], dtype: torch.dtype):
    generator = torch.Generator(device=DEV).manual_seed(len(shape) * shape[-1] + shape[0])
    x = torch.randn(shape, generator=generator, device=DEV) * 3
    rows = x.view(-1, shape[-1])
    rows[0] = 0  # An all-zero head vector: norm 0, and a finite gradient.
    if rows.shape[0] > 1:
        rows[1] *= 1e-3  # Two orders under the threshold: the unclipped branch.
    scale = 1 + 0.5 * torch.randn(shape[-2:], generator=generator, device=DEV)
    cotangent = torch.randn(shape, generator=generator, device=DEV)
    return x.to(dtype), scale, cotangent


def _worst(candidate, reference) -> float:
    return max(fro_rel_err(c, r) for c, r in zip(candidate, reference, strict=True) if r.norm() > 0)


def _errors(shape, dtype, *, scaled: bool, scale_dtype: torch.dtype | None = None):
    x, scale, cotangent = _inputs(shape, dtype)
    if scaled:
        scale = scale.to(scale_dtype or dtype)
        reference = _vjp(_upstream_scaled_l2_clip, (x.double(), scale.double(), THRESHOLD), cotangent.double())
        stock = _worst(_vjp(_upstream_scaled_l2_clip, (x, scale, THRESHOLD), cotangent), reference)
        fused = _worst(_vjp(scaled_l2_clip, (x, scale, THRESHOLD), cotangent), reference)
    else:
        reference = _vjp(_upstream_l2_clip, (x.double(), THRESHOLD), cotangent.double())
        stock = _worst(_vjp(_upstream_l2_clip, (x, THRESHOLD), cotangent), reference)
        fused = _worst(_vjp(l2_clip, (x, THRESHOLD), cotangent), reference)
    return fused, max(FLOORS[dtype], STOCK_ERROR_RATIO * stock), (x, scale, cotangent, reference)


def check_kernel_matches_fp64_no_worse_than_upstream() -> None:
    for dtype in FLOORS:
        for shape in SHAPES:
            for scaled in (False, True):
                fused, bound, _ = _errors(shape, dtype, scaled=scaled)
                assert fused <= bound, f"{shape} {dtype} scaled={scaled}: {fused:.2e} > {bound:.2e}"


def check_the_scale_may_be_fp32_over_half_states() -> None:
    """A run keeps its scale in fp32 masters over states at the run dtype; the kernel forms the same fp32 product."""
    fused, bound, _ = _errors(SHAPES[0], torch.bfloat16, scaled=True, scale_dtype=torch.float32)
    assert fused <= bound, f"{fused:.2e} > {bound:.2e}"


def check_negative_controls_fail() -> None:
    fused, bound, (x, scale, cotangent, reference) = _errors(SHAPES[0], torch.bfloat16, scaled=True)
    assert fused <= bound

    def lost_gradient(ctx, grad_out):
        x, scale = ctx.saved_tensors
        return torch.zeros_like(x), torch.zeros_like(scale), None

    with mock.patch.object(kernels._ScaledL2Clip, "backward", lost_gradient):
        broken = _worst(_vjp(scaled_l2_clip, (x, scale, THRESHOLD), cotangent), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost backward scored {broken:.2e} against {bound:.2e}"
    doubled_run = _vjp(lambda t, s, tau: scaled_l2_clip(t, s, tau) * 2, (x, scale, THRESHOLD), cotangent)
    doubled = _worst(doubled_run, reference)
    assert doubled > CONTROL_MARGIN * bound, f"a doubled output scored {doubled:.2e} against {bound:.2e}"


def check_the_modules_run_the_kernels_on_cuda_only() -> None:
    x = torch.randn(2, 7, 3, 32, generator=torch.Generator(device=DEV).manual_seed(3), device=DEV).to(torch.bfloat16)
    for plain, scaled in zip(family._L2_CLIPS, family._SCALED_L2_CLIPS, strict=True):
        clip = plain(threshold=THRESHOLD)
        with mock.patch.object(family, "l2_clip", wraps=l2_clip) as kernel:
            out = clip(x)
            assert kernel.call_count == 1, f"{plain.__name__}: a CUDA bf16 input did not run the kernel"
            torch.testing.assert_close(out, _upstream_l2_clip(x, THRESHOLD), rtol=1e-2, atol=1e-2)
            clip(x.cpu())
            clip(x.double())
            clip(x[:0])
            assert kernel.call_count == 1, f"{plain.__name__}: a CPU, fp64 or empty input ran the kernel"
        module = scaled(x.shape[-2], x.shape[-1], THRESHOLD).to(DEV)
        with mock.patch.object(family, "scaled_l2_clip", wraps=scaled_l2_clip) as kernel:
            out = module(x)
            assert kernel.call_count == 1, f"{scaled.__name__}: a CUDA bf16 input did not run the kernel"
            upstream_out = _upstream_scaled_l2_clip(x, module.scale.detach(), THRESHOLD)
            torch.testing.assert_close(out, upstream_out, rtol=1e-2, atol=1e-2)
            module(x.double())
            module(x[:0])
            module.cpu()(x.cpu())
            assert kernel.call_count == 1, f"{scaled.__name__}: a CPU, fp64 or empty input ran the kernel"


def _model(name: str):
    torch.manual_seed(0)
    return tiny_family_model(TINY_MOE_FAMILIES[name]).to(torch.bfloat16).to(DEV)


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def check_no_compile_after_the_warm_up(name: str) -> None:
    model = _model(name)
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    kernel_warmups.register_kernel_warmup(warm_l2_clips)
    kernel_warmups.warm_registered_kernels(model)
    warm = _compiled_binaries()
    assert warm > 0, f"{name}: the warm-up compiled nothing"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    input_ids = torch.randint(3, 500, (1, LENGTH), device=DEV, generator=torch.Generator(device=DEV).manual_seed(1))
    with (
        mock.patch.object(family, "l2_clip", wraps=l2_clip) as plain,
        mock.patch.object(family, "scaled_l2_clip", wraps=scaled_l2_clip) as scaled,
    ):
        model(input_ids=input_ids, labels=input_ids, use_cache=False).loss.backward()
    assert plain.call_count + scaled.call_count > 0, f"{name}: no L2 clip reached the patched forwards"
    log(f"  {name}: {plain.call_count} clip and {scaled.call_count} scaled clip calls, {warm} binaries warmed")
    assert _compiled_binaries() == warm, f"{name}: {_compiled_binaries() - warm} binaries compiled after the warm-up"


def check_a_missing_warm_up_is_caught_by_the_count() -> None:
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    _vjp(l2_clip, (*_inputs((2, 19, 5, 32), torch.bfloat16)[:1], THRESHOLD), torch.ones(2, 19, 5, 32, device=DEV))
    assert _compiled_binaries() > 0


@gpu_test_main(exact_world_size=1, prefix="inkling2_l2_clip", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_fp64", check_kernel_matches_fp64_no_worse_than_upstream)
    record_check(checks, "fp32_scale", check_the_scale_may_be_fp32_over_half_states)
    record_check(checks, "negative_controls", check_negative_controls_fail)
    record_check(checks, "cuda_only", check_the_modules_run_the_kernels_on_cuda_only)
    for name in ("inkling2_text", "inkling2_loop_text"):
        record_check(checks, f"no_compile_after_warm_up[{name}]", lambda: check_no_compile_after_the_warm_up(name))
    record_check(checks, "missing_warm_up_compiles", check_a_missing_warm_up_is_caught_by_the_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
