#!/usr/bin/env python
"""Inkling 2's attention on the relative-attention Triton kernel: output and the query, key, value, relative-bias and
sink gradients against FlexAttention in fp32, no further from it than FlexAttention at the same 16-bit dtype, over
sliding and full layers, grouped heads, two rows, packed documents, padding and lengths around the tiles; a lost bias
gradient fails the bound; and after the load-time warm-up neither layer kind compiles a kernel."""

from unittest import mock

import torch

from halo.kernels import relative_attention as kernels
from halo.models.attention import inkling2_relative_flex as flex
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEV = "cuda"
HEADS, KV_HEADS, HEAD_DIM = 6, 2, 128
EXTENT = 64
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what FlexAttention loses at the same dtype
# against its fp32 run, whichever is larger.
FLOOR = 2e-2
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 5.0
LENGTHS = (1, 63, 64, 65, 200, 300)
_KERNEL_FUNCTIONS = (
    kernels._relative_attention_fwd_kernel,
    kernels._relative_attention_dkv_kernel,
    kernels._relative_attention_dq_kernel,
)


def _inputs(length: int, batch: int, *, documents: bool, padded: bool, dtype=torch.bfloat16):
    generator = torch.Generator(device=DEV).manual_seed(length * 10 + batch)

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, device=DEV, generator=generator) * scale).to(dtype)

    query, key, value = (
        rand(batch, HEADS, length, HEAD_DIM),
        rand(batch, KV_HEADS, length, HEAD_DIM),
        rand(batch, KV_HEADS, length, HEAD_DIM),
    )
    # The relative-logits patch's layout, a transposed [batch, seq, heads, extent].
    bias = rand(batch, length, HEADS, EXTENT, scale=2.0).transpose(1, 2)
    sinks = rand(batch, HEADS, length, 1)
    positions = torch.arange(length, device=DEV)
    if documents and length > 3:
        positions = torch.cat([positions[: length // 3], positions[: length - length // 3]])
    position_ids = positions.unsqueeze(0).expand(batch, -1).contiguous()
    mask = None
    if padded and length > 4:
        mask = torch.ones(batch, length, dtype=torch.long, device=DEV)
        mask[-1, : length // 4] = 0
    cotangent = torch.randn(batch, length, HEADS, HEAD_DIM, device=DEV, generator=generator)
    return [query, key, value, bias, sinks], position_ids, mask, cotangent


def _vjp(leaves, position_ids, mask, cotangent, window, *, kernel: bool):
    leaves = [t.detach().clone().requires_grad_() for t in leaves]
    query, key, value, bias, sinks = leaves
    with mock.patch.object(flex, "_uses_relative_attention_kernel", side_effect=lambda *_: kernel) as uses:
        out, _ = flex.inkling2_relative_flex_attention(
            None, query, key, value, mask, HEAD_DIM**-0.5, sliding_window=window, position_bias=bias, sinks=sinks,
            position_ids=position_ids,
        )  # fmt: skip
    assert uses.called, "the attention never asked which path to take"
    grads = torch.autograd.grad(out, leaves, cotangent.to(out.dtype))
    return [out.detach(), *grads]


def _worst(candidate, reference) -> float:
    return max(fro_rel_err(c.float(), r.float()) for c, r in zip(candidate, reference, strict=True) if r.norm() > 0)


def _errors(length, batch, window, *, documents=False, padded=False):
    leaves, position_ids, mask, cotangent = _inputs(length, batch, documents=documents, padded=padded)
    reference = _vjp([t.float() for t in leaves], position_ids, mask, cotangent, window, kernel=False)
    stock = _worst(_vjp(leaves, position_ids, mask, cotangent, window, kernel=False), reference)
    fused = _worst(_vjp(leaves, position_ids, mask, cotangent, window, kernel=True), reference)
    return fused, max(FLOOR, STOCK_ERROR_RATIO * stock), (leaves, position_ids, mask, cotangent, reference)


def check_matches_flex_fp32_no_worse_than_flex_bf16() -> None:
    for window in (None, EXTENT):
        for length in LENGTHS:
            for batch, documents, padded in ((1, False, False), (2, False, True), (1, True, False)):
                fused, bound, _ = _errors(length, batch, window, documents=documents, padded=padded)
                label = f"window={window} length={length} batch={batch} documents={documents} padded={padded}"
                assert fused <= bound, f"{label}: {fused:.2e} > {bound:.2e}"
    log("  every case within FlexAttention's own bf16 error")


def check_a_lost_bias_gradient_fails() -> None:
    fused, bound, (leaves, position_ids, mask, cotangent, reference) = _errors(200, 1, EXTENT)
    assert fused <= bound
    original = kernels._RelativeAttention.backward

    def no_bias_gradient(ctx, grad_out):
        grads = list(original(ctx, grad_out))
        grads[3] = torch.zeros_like(grads[3])
        return tuple(grads)

    with mock.patch.object(kernels._RelativeAttention, "backward", no_bias_gradient):
        broken = _worst(_vjp(leaves, position_ids, mask, cotangent, EXTENT, kernel=True), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost bias gradient scored {broken:.2e} against {bound:.2e}"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def check_no_compile_after_the_warm_up() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    calls = {flex._WarmupCall(HEADS, KV_HEADS, HEAD_DIM, EXTENT, HEAD_DIM**-0.5, window) for window in (None, EXTENT)}
    with mock.patch.object(flex, "_warmup_calls", return_value=calls):
        flex.warm_inkling2_relative_flex_kernels(torch.nn.Module(), dtype=torch.bfloat16)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled no relative-attention kernel"
    for window in (None, EXTENT):
        for length in LENGTHS:
            leaves, position_ids, mask, cotangent = _inputs(length, 2, documents=True, padded=True)
            _vjp(leaves, position_ids, mask, cotangent, window, kernel=True)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_attention_kernel", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_flex_fp32", check_matches_flex_fp32_no_worse_than_flex_bf16)
    record_check(checks, "lost_bias_gradient_fails", check_a_lost_bias_gradient_fails)
    record_check(checks, "no_compile_after_warm_up", check_no_compile_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
