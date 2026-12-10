#!/usr/bin/env python
"""Inkling 2's short causal depthwise convolution on its Triton kernel: the forward and the states' gradient against
upstream's eager module on the same bf16 and fp32 inputs, at channel counts, tap counts and sequence lengths on and off
the tile's multiples; the frozen weight refused; and after the load-time warm-up no call compiles a kernel."""

import math

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopShortConvolution

from halo.kernels import inkling2_short_conv as kernels
from halo.kernels.inkling2_short_conv import short_conv, warm_short_conv_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# Mini's convolution width and a narrow one off the 128-wide tile, its tap counts, and sequences either side of the
# 32-row tile: a single row, a partial one, a multiple, a token past one and a long one.
CHANNELS = (64, 2304)
KERNEL_SIZES = (2, 3, 4)
SEQUENCES = (1, 3, 37, 1000, 4096)
BATCHES = (1, 2)
# The forward rounds to the input dtype once and the gradient sums one product per tap in fp32: these hold the kernel
# to upstream's own rounding at the same dtype, and to true fp32 where both compute there.
TOLERANCES = {
    torch.bfloat16: ((8e-3, 1e-6), (2e-2, 1e-4)),
    torch.float32: ((1e-5, 1e-6), (1e-5, 1e-6)),
}
_KERNEL_FUNCTIONS = (kernels._short_conv_fwd_kernel, kernels._short_conv_bwd_kernel)


def _upstream_forward(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``Inkling2LoopShortConvolution.forward`` on the training path: ``cache=None``, no ``conv_mask`` and no
    ``seq_idx``, so the module convolves one sequence at a time and adds its residual back. Its parameters stay fp32,
    as upstream keeps them, so the convolution runs where this kernel computes rather than at the states' dtype."""
    module = Inkling2LoopShortConvolution(x.shape[-1], weight.shape[-1], layer_idx=0, conv_idx=0)
    module = module.to(device=DEV, dtype=torch.float32)
    with torch.no_grad():
        module.conv1d.weight.copy_(weight.float().unsqueeze(1))
    module.requires_grad_(False)
    return module(x)


def _inputs(batch: int, seq: int, channels: int, kernel_size: int, dtype: torch.dtype):
    generator = torch.Generator(device=DEV).manual_seed(7 + batch * 1000 + seq * 10 + channels + kernel_size)
    x = torch.randn(batch, seq, channels, generator=generator, device=DEV) * 3
    weight = torch.randn(channels, kernel_size, generator=generator, device=DEV) * 0.5
    cotangent = torch.randn(batch, seq, channels, generator=generator, device=DEV)
    return x.to(dtype), weight.to(dtype), cotangent.to(dtype)


def _vjp(forward, x: torch.Tensor, weight: torch.Tensor, cotangent: torch.Tensor):
    """``(output, the states' gradient)`` of ``forward(x, weight)`` for ``cotangent`` at the output's dtype."""
    x = x.detach().clone().requires_grad_()
    out = forward(x, weight)
    out.backward(cotangent.to(out.dtype))
    return out.detach(), x.grad


def check_kernel_matches_upstream() -> None:
    for dtype, ((forward_rtol, forward_atol), (grad_rtol, grad_atol)) in TOLERANCES.items():
        for channels in CHANNELS:
            for kernel_size in KERNEL_SIZES:
                for batch in BATCHES:
                    for seq in SEQUENCES:
                        x, weight, cotangent = _inputs(batch, seq, channels, kernel_size, dtype)
                        out, dx = _vjp(short_conv, x, weight, cotangent)
                        stock, dstock = _vjp(_upstream_forward, x, weight, cotangent)
                        case = f"{batch, seq, channels} K={kernel_size} {dtype}"
                        torch.testing.assert_close(out, stock, rtol=forward_rtol, atol=forward_atol, msg=case)
                        torch.testing.assert_close(dx, dstock, rtol=grad_rtol, atol=grad_atol, msg=case)


def check_the_taps_stop_at_a_sequence_start() -> None:
    """A row's taps above a sequence's first read nothing, and never the previous batch row's: on one-token sequences
    the output is ``(x + w[:, -1] * x) / sqrt(K + 1)`` and each row keeps its own value."""
    for kernel_size in KERNEL_SIZES:
        x, weight, _ = _inputs(2, 1, 64, kernel_size, torch.bfloat16)
        out = short_conv(x, weight)
        expected = (x.float() + x.float() * weight.float()[:, -1][None, None, :]) / math.sqrt(kernel_size + 1)
        torch.testing.assert_close(
            out, expected.to(x.dtype), rtol=8e-3, atol=1e-6, msg=f"K={kernel_size} one-token sequences"
        )


def check_a_trainable_weight_is_refused() -> None:
    x, weight, _ = _inputs(1, 37, 64, 3, torch.bfloat16)
    weight = weight.detach().clone().requires_grad_()
    try:
        short_conv(x, weight)
    except ValueError:
        return
    raise AssertionError("short_conv ran a weight that takes a gradient")


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def check_no_compile_after_the_warm_up() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    for dtype in TOLERANCES:
        warm_short_conv_kernels(torch.device(DEV), dtype, CHANNELS[-1], KERNEL_SIZES[-1])
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for dtype in TOLERANCES:
        for batch in BATCHES:
            for seq in SEQUENCES:
                _vjp(short_conv, *_inputs(batch, seq, CHANNELS[-1], KERNEL_SIZES[-1], dtype))
    log(f"  {warm} binaries warmed, {_compiled_binaries()} after the calls")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


@gpu_test_main(exact_world_size=1, prefix="inkling2_short_conv", partial_state=False)
def run(ctx) -> dict:
    # Upstream's fallback is an fp32 ``conv1d``, which cudnn would take for TF32 on a machine that allows it, while
    # this kernel never leaves fp32.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    checks: dict[str, bool] = {}
    record_check(checks, "matches_upstream", check_kernel_matches_upstream)
    record_check(checks, "taps_stop_at_a_sequence_start", check_the_taps_stop_at_a_sequence_start)
    record_check(checks, "frozen_weight", check_a_trainable_weight_is_refused)
    record_check(checks, "no_compile_after_the_warm_up", check_no_compile_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
