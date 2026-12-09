#!/usr/bin/env python
"""Inkling 2's attention residual on its Triton kernel: output and the block, partial and query gradients against an fp64
copy of the matmul form, no further from it than that form at the same dtype, over block counts, query counts, dtypes,
widths and a strided slice of blocks; more blocks than the slots raise; the patched residuals run the kernel on CUDA
only; the tiny Inkling 2 and Inkling-2-Mini train to the matmul form's loss and gradients under reentrant
checkpointing; and after the load-time warm-up no step compiles a kernel."""

from unittest import mock

import torch

from halo.kernels import attention_residual as kernels
from halo.kernels.attention_residual import attention_residual
from halo.models import kernel_warmups
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_attention_residuals
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
EPS = 1e-6
SLOTS = 8
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what the matmul form loses at the same
# dtypes against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0
# (finished blocks, queries, width): none, one and up to Mini's five finished blocks; one, three and four queries;
# Mini's width and two narrower ones, each short of a power of two so a row's tile masks columns.
CASES = ((0, 1, 300), (1, 1, 2304), (3, 3, 2304), (5, 4, 2304), (4, 4, 300), (2, 3, 40))
POSITIONS = (2, 19)
MODEL_FP32_LOSS_TOL = 1e-5
MODEL_FP32_GRAD_TOL = 1e-4
LENGTH = 48
_KERNEL_FUNCTIONS = (kernels._residual_fwd_kernel, kernels._residual_bwd_kernel)


def _matmul_form(blocks, partial, queries):
    """The family's matmul forward: the weightless norm in the stack's precision, a softmax over the blocks."""
    dtype = torch.float64 if blocks.dtype == torch.float64 else torch.float32
    stacked = torch.cat([blocks.to(dtype), partial.to(dtype).unsqueeze(-2)], dim=-2)
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + EPS)
    weights = (stacked @ queries.to(dtype).T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _inputs(n_blocks, n_queries, hidden, block_dtype, partial_dtype, *, strided=False):
    generator = torch.Generator(device=DEV).manual_seed(n_blocks * 100 + n_queries * 10 + hidden)
    # A strided slice: the finished blocks a message residual reads are the tail of a larger stack.
    lead = 2 if strided else 0
    blocks = torch.randn(*POSITIONS, lead + n_blocks, hidden, generator=generator, device=DEV)[:, :, lead:]
    partial = torch.randn(*POSITIONS, hidden, generator=generator, device=DEV) * 2
    partial[0, 0] = 0  # An all-padding position.
    queries = torch.randn(n_queries, hidden, generator=generator, device=DEV)
    cotangent = torch.randn(*POSITIONS, n_queries, hidden, generator=generator, device=DEV)
    return blocks.to(block_dtype), partial.to(partial_dtype), queries, cotangent


def _vjp(fn, blocks, partial, queries, cotangent):
    leaves = [t.detach().clone().requires_grad_() for t in (blocks, partial, queries)]
    if blocks.stride() != leaves[0].stride():
        leaves[0] = blocks.detach().requires_grad_()
    out = fn(*leaves)
    grads = torch.autograd.grad(out, leaves, cotangent.to(out.dtype), allow_unused=True)
    return [out.detach(), *(torch.zeros_like(leaf) if g is None else g for leaf, g in zip(leaves, grads, strict=True))]


def _worst(candidate, reference) -> float:
    return max(fro_rel_err(c.double(), r) for c, r in zip(candidate, reference, strict=True) if r.norm() > 0)


def _kernel(blocks, partial, queries):
    return attention_residual(blocks, partial, queries, EPS, SLOTS)


def _errors(case, block_dtype, partial_dtype, *, strided=False):
    blocks, partial, queries, cotangent = _inputs(*case, block_dtype, partial_dtype, strided=strided)
    reference = _vjp(_matmul_form, blocks.double(), partial.double(), queries.double(), cotangent.double())
    stock = _worst(_vjp(_matmul_form, blocks, partial, queries, cotangent), reference)
    fused = _worst(_vjp(_kernel, blocks, partial, queries, cotangent), reference)
    floor = max(FLOORS[block_dtype], FLOORS[partial_dtype])
    return fused, max(floor, STOCK_ERROR_RATIO * stock), (blocks, partial, queries, cotangent, reference)


def check_kernel_matches_fp64_no_worse_than_the_matmul_form() -> None:
    for case in CASES:
        for block_dtype in FLOORS:
            for partial_dtype in FLOORS:
                for strided in (False, True):
                    fused, bound, _ = _errors(case, block_dtype, partial_dtype, strided=strided)
                    label = f"{case} blocks {block_dtype} partial {partial_dtype} strided={strided}"
                    assert fused <= bound, f"{label}: {fused:.2e} > {bound:.2e}"


def check_negative_controls_fail() -> None:
    fused, bound, (blocks, partial, queries, cotangent, reference) = _errors(CASES[3], torch.bfloat16, torch.float32)
    assert fused <= bound

    def no_block_gradient(ctx, grad_out):
        dblocks, dpartial, dqueries, *rest = original(ctx, grad_out)
        return (torch.zeros_like(dblocks), dpartial, dqueries, *rest)

    original = kernels._AttentionResidual.backward
    with mock.patch.object(kernels._AttentionResidual, "backward", no_block_gradient):
        broken = _worst(_vjp(_kernel, blocks, partial, queries, cotangent), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost block gradient scored {broken:.2e} against {bound:.2e}"
    flipped = _worst(_vjp(_kernel, blocks, partial, -queries, cotangent), reference)
    assert flipped > CONTROL_MARGIN * bound, f"flipped queries scored {flipped:.2e} against {bound:.2e}"


def check_more_blocks_than_slots_raise() -> None:
    blocks, partial, queries, _ = _inputs(SLOTS, 1, 64, torch.bfloat16, torch.float32)
    try:
        attention_residual(blocks, partial, queries, EPS, SLOTS)
    except ValueError as error:
        assert "block slots" in str(error), error
    else:
        raise AssertionError(f"{SLOTS} finished blocks ran in {SLOTS} slots")


def _model(name: str):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[name])
    excite_messages(model)
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param_name.endswith(("_input.query", "message_input.query")):
                param.normal_()
    return model.to(DEV)


def check_the_residuals_run_the_kernel_on_cuda_only() -> None:
    model = _model("inkling2_loop_text")
    input_ids = torch.randint(3, 500, (1, LENGTH), device=DEV)
    with mock.patch.object(family, "attention_residual", wraps=attention_residual) as kernel:
        model(input_ids=input_ids, use_cache=False)
        residuals = sum(isinstance(m, family._RESIDUALS) for m in model.modules())
        assert kernel.call_count >= residuals, f"{kernel.call_count} kernel calls for {residuals} residuals"
        kernel.reset_mock()
        model.cpu()(input_ids=input_ids.cpu(), use_cache=False)
        assert kernel.call_count == 0, "a CPU forward ran the kernel"


def _loss_and_grads(model, input_ids, *, kernel: bool):
    model.zero_grad(set_to_none=True)
    with mock.patch.object(family, "_uses_residual_kernel", side_effect=lambda *_: kernel):
        loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.item(), grads


def check_model_matches_the_matmul_form_under_reentrant_checkpointing(name: str) -> None:
    model = _model(name)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    input_ids = torch.randint(3, 500, (2, LENGTH), device=DEV, generator=torch.Generator(device=DEV).manual_seed(1))
    stock_loss, stock = _loss_and_grads(model, input_ids, kernel=False)
    loss, grads = _loss_and_grads(model, input_ids, kernel=True)
    assert abs(loss - stock_loss) <= MODEL_FP32_LOSS_TOL * abs(stock_loss), (name, loss, stock_loss)
    assert grads.keys() == stock.keys()
    assert any(n.endswith("query") for n in grads), f"{name}: no residual query trained"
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
    kernel_warmups.register_kernel_warmup(warm_attention_residuals)
    kernel_warmups.warm_registered_kernels(model)
    warm = _compiled_binaries()
    assert warm > 0, f"{name}: the warm-up compiled nothing"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    for length in (1, 17, LENGTH):
        input_ids = torch.randint(3, 500, (2, length), device=DEV)
        model(input_ids=input_ids, labels=input_ids, use_cache=False).loss.backward()
    assert _compiled_binaries() == warm, f"{name}: {_compiled_binaries() - warm} binaries compiled after the warm-up"


@gpu_test_main(exact_world_size=1, prefix="inkling2_attention_residual_kernel", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_fp64", check_kernel_matches_fp64_no_worse_than_the_matmul_form)
    record_check(checks, "negative_controls", check_negative_controls_fail)
    record_check(checks, "slots_raise", check_more_blocks_than_slots_raise)
    record_check(checks, "cuda_only", check_the_residuals_run_the_kernel_on_cuda_only)
    for name in ("inkling2_text", "inkling2_loop_text"):
        record_check(
            checks,
            f"model[{name}]",
            lambda: check_model_matches_the_matmul_form_under_reentrant_checkpointing(name),
        )
        record_check(checks, f"no_compile_after_warm_up[{name}]", lambda: check_no_compile_after_the_warm_up(name))
    return {"checks": checks}


if __name__ == "__main__":
    run()
