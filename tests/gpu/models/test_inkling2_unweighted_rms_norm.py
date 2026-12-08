#!/usr/bin/env python
"""Inkling 2's weightless RMS norm on its Triton kernel: forward and backward against an fp64 copy of upstream's form,
no further from it than upstream's own at the same dtype, on hidden-width stacks and head-width rows; the patched
module runs the kernel on CUDA only; the tiny Inkling 2 and Inkling-2-Mini train to upstream's loss and gradients under
reentrant checkpointing; and after the load-time warm-up no step compiles a kernel."""

from unittest import mock

import torch

from halo.kernels import gated_residual as kernels
from halo.kernels.gated_residual import unweighted_rms_norm
from halo.models import kernel_warmups
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_unweighted_rms_norms
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
EPS = 1e-6
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what upstream's form loses at the same
# dtype against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed norm must miss the same bound by.
CONTROL_MARGIN = 10.0
# Mini's hidden-width stack of block states, its head-width value rows, a width off the 512 tile, one past it, a row of
# one feature, and a single row.
SHAPES = ((2, 19, 5, 2304), (3, 37, 8, 128), (11, 300), (4, 1100), (6, 1), (1, 2304))
MODEL_FP32_LOSS_TOL = 1e-5
MODEL_FP32_GRAD_TOL = 1e-4
LENGTH = 48
# Triton specializes an integer argument on divisibility by 16, so 512 and 4096 are in beside the odd counts.
ROW_COUNTS = (1, 37, 512, 513, 2049, 4096, 4100)
_KERNEL_FUNCTIONS = (kernels._norm_fwd_kernel, kernels._norm_bwd_kernel)


def _upstream(x: torch.Tensor) -> torch.Tensor:
    """transformers' ``Inkling2UnweightedRMSNorm.forward``, which both families copy."""
    dtype = x.dtype
    x = x.float() if dtype != torch.float64 else x
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)).to(dtype)


def _vjp(norm, x: torch.Tensor, cotangent: torch.Tensor):
    x = x.detach().clone().requires_grad_()
    out = norm(x)
    out.backward(cotangent.to(out.dtype))
    return out.detach(), x.grad


def _inputs(shape: tuple[int, ...], dtype: torch.dtype):
    generator = torch.Generator(device=DEV).manual_seed(len(shape) * shape[-1])
    x = torch.randn(shape, generator=generator, device=DEV) * 3
    x.view(-1, shape[-1])[0] = 0  # An all-padding row: rsqrt(eps), and a finite gradient.
    cotangent = torch.randn(shape, generator=generator, device=DEV)
    return x.to(dtype), cotangent


def _worst(candidate, reference) -> float:
    return max(fro_rel_err(c, r) for c, r in zip(candidate, reference, strict=True) if r.norm() > 0)


def _errors(shape, dtype):
    x, cotangent = _inputs(shape, dtype)
    reference = _vjp(_upstream, x.double(), cotangent.double())
    stock = _worst(_vjp(_upstream, x, cotangent), reference)
    fused = _worst(_vjp(lambda t: unweighted_rms_norm(t, EPS), x, cotangent), reference)
    return fused, max(FLOORS[dtype], STOCK_ERROR_RATIO * stock), (x, cotangent, reference)


def check_kernel_matches_fp64_no_worse_than_upstream() -> None:
    for dtype in FLOORS:
        for shape in SHAPES:
            fused, bound, _ = _errors(shape, dtype)
            assert fused <= bound, f"{shape} {dtype}: {fused:.2e} > {bound:.2e}"


def check_negative_controls_fail() -> None:
    fused, bound, (x, cotangent, reference) = _errors(SHAPES[0], torch.bfloat16)
    assert fused <= bound

    def lost_gradient(ctx, grad_out):
        return torch.zeros(ctx.shape, device=DEV, dtype=grad_out.dtype), None

    with mock.patch.object(kernels._UnweightedRMSNorm, "backward", lost_gradient):
        broken = _worst(_vjp(lambda t: unweighted_rms_norm(t, EPS), x, cotangent), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost backward scored {broken:.2e} against {bound:.2e}"
    unscaled = _worst(_vjp(lambda t: unweighted_rms_norm(t * 2, EPS) * 2, x, cotangent), reference)
    assert unscaled > CONTROL_MARGIN * bound, f"a doubled output scored {unscaled:.2e} against {bound:.2e}"


def check_the_module_runs_the_kernel_on_cuda_only() -> None:
    for name in ("inkling2_text", "inkling2_loop_text"):
        norm_cls = type(_find_norm(_model(name)))
        module = norm_cls(eps=EPS)
        x, _ = _inputs((2, 7, 64), torch.bfloat16)
        with mock.patch.object(family, "unweighted_rms_norm", wraps=unweighted_rms_norm) as kernel:
            out = module(x)
            assert kernel.call_count == 1, f"{name}: a CUDA bf16 input did not run the kernel"
            torch.testing.assert_close(out, _upstream(x), rtol=0, atol=1e-2)
            module(x.cpu())
            module(x.double())
            module(x[:0])
            assert kernel.call_count == 1, f"{name}: a CPU, fp64 or empty input ran the kernel"


def _model(name: str):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[name])
    excite_messages(model)
    return model.to(DEV)


def _find_norm(model):
    return next(m for m in model.modules() if isinstance(m, family._UNWEIGHTED_NORMS))


def _loss_and_grads(model, input_ids, *, kernel: bool):
    """One step's loss and gradients, every weightless norm on the kernel or on upstream's form; in kernel mode each
    norm call must have run it, so a silent fallback cannot make the two agree."""
    model.zero_grad(set_to_none=True)
    norm = unweighted_rms_norm if kernel else lambda x, eps: _upstream(x)
    with mock.patch.object(family, "unweighted_rms_norm", wraps=norm) as calls:
        loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        loss.backward()
    assert calls.call_count > 0, "no weightless norm reached the patched forward"
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.item(), grads


def check_model_matches_upstream_under_reentrant_checkpointing(name: str) -> None:
    model = _model(name)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    input_ids = torch.randint(3, 500, (2, LENGTH), device=DEV, generator=torch.Generator(device=DEV).manual_seed(1))
    stock_loss, stock = _loss_and_grads(model, input_ids, kernel=False)
    loss, grads = _loss_and_grads(model, input_ids, kernel=True)
    assert abs(loss - stock_loss) <= MODEL_FP32_LOSS_TOL * abs(stock_loss), (name, loss, stock_loss)
    assert grads.keys() == stock.keys()
    worst = max(fro_rel_err(grads[n], g) for n, g in stock.items() if g.norm() > 0)
    log(f"  {name}: loss {loss:.6f} vs {stock_loss:.6f}, worst gradient gap {worst:.2e}")
    assert worst < MODEL_FP32_GRAD_TOL, f"{name}: {worst:.2e}"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def check_no_compile_after_the_warm_up(name: str) -> None:
    model = _model(name).to(torch.bfloat16)
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    kernel_warmups.register_kernel_warmup(warm_unweighted_rms_norms)
    kernel_warmups.warm_registered_kernels(model)
    warm = _compiled_binaries()
    assert warm > 0, f"{name}: the warm-up compiled nothing"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    for rows in ROW_COUNTS[:3]:
        input_ids = torch.randint(3, 500, (1, rows + 1), device=DEV)
        model(input_ids=input_ids, labels=input_ids, use_cache=False).loss.backward()
    for rows in ROW_COUNTS:
        for dtype, width in ((torch.float32, model.config.get_text_config().hidden_size), (torch.bfloat16, 32)):
            _vjp(lambda t: unweighted_rms_norm(t, EPS), *_inputs((rows, width), dtype))
    assert _compiled_binaries() == warm, f"{name}: {_compiled_binaries() - warm} binaries compiled after the warm-up"


def check_a_missing_warm_up_is_caught_by_the_count() -> None:
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    _vjp(lambda t: unweighted_rms_norm(t, EPS), *_inputs((37, 300), torch.bfloat16))
    assert _compiled_binaries() > 0


@gpu_test_main(exact_world_size=1, prefix="inkling2_unweighted_rms_norm", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_fp64", check_kernel_matches_fp64_no_worse_than_upstream)
    record_check(checks, "negative_controls", check_negative_controls_fail)
    record_check(checks, "cuda_only", check_the_module_runs_the_kernel_on_cuda_only)
    for name in ("inkling2_text", "inkling2_loop_text"):
        record_check(
            checks,
            f"model[{name}]",
            lambda: check_model_matches_upstream_under_reentrant_checkpointing(name),
        )
        record_check(checks, f"no_compile_after_warm_up[{name}]", lambda: check_no_compile_after_the_warm_up(name))
    record_check(checks, "missing_warm_up_compiles", check_a_missing_warm_up_is_caught_by_the_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
