#!/usr/bin/env python
"""Inkling-2-Mini's per-layer pieces at the reference row's lengths, on one GPU: the weightless norm and the attention
residuals in their eager form and on the toolkit's kernels, and the relative-flex attention under a sweep of backward
tiles. Each line gives ms per call forward and forward + backward, the bytes or FLOPs the call needs at least, and the
share of the device's bandwidth or bf16 peak that reaches.

    python tests/gpu/profiling/benchmark_inkling2_kernels.py --tokens 1024 16384 --peak-tbps 4.8 --peak-tflops 989
"""

import argparse
from unittest import mock

import torch
from triton.testing import do_bench

from halo.kernels.attention_residual import attention_residual
from halo.kernels.gated_residual import unweighted_rms_norm
from halo.models.attention import inkling2_relative_flex as flex

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, WINDOW, REL_EXTENT = 2304, 24, 8, 128, 1024, 1024
EPS = 1e-6
# The finished blocks a residual sees late in Mini's stack, and the slots its config gives the kernel.
BLOCKS, SLOTS = 4, 6
# Backward tiles to sweep beside the toolkit's pinned ones and FlexAttention's own defaults.
TILE_SWEEP = {
    "toolkit": dict(flex._KERNEL_OPTIONS),
    "default": None,
    "m64n64": {"BLOCK_M1": 64, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 64},
    "m32n128": {"BLOCK_M1": 32, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": 32},
    "m64n128w8": {"BLOCK_M1": 64, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": 64, "num_warps": 8},
    "m32n64s3": {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32, "num_stages": 3},
}


def _times(fn, leaves) -> tuple[float, float]:
    """``(forward ms, forward + backward ms)``, each the median of ``do_bench``'s timed calls."""
    forward = do_bench(lambda: fn(), warmup=10, rep=100)

    def step():
        out = fn()
        torch.autograd.grad(out, leaves, torch.ones_like(out), allow_unused=True)

    return forward, do_bench(step, warmup=10, rep=100)


def _line(name, eager, kernel, need_bytes=None, need_flops=None, peak_tbps=4.8, peak_tflops=989.0):
    out = f"{name:<44} "
    if eager:
        out += f"eager {eager[0]:7.3f}/{eager[1]:7.3f} ms   "
    out += f"kernel {kernel[0]:7.3f}/{kernel[1]:7.3f} ms"
    if eager:
        out += f"   speedup {eager[1] / kernel[1]:5.2f}x"
    if need_bytes:
        out += (
            f"   floor {need_bytes / peak_tbps / 1e9:6.3f} ms ({need_bytes / kernel[1] / 1e9 / peak_tbps:5.1%} of bw)"
        )
    if need_flops:
        out += (
            f"   {need_flops / kernel[1] / 1e9:6.1f} TFLOP/s ({need_flops / kernel[1] / 1e9 / peak_tflops:5.1%} peak)"
        )
    print(out, flush=True)


def _eager_norm(x):
    dtype = x.dtype
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)).to(dtype)


def _matmul_residual(blocks, partial, queries):
    """The family's off-CUDA forward: the fp32 stack, its norm, a softmax over the blocks and the weighted sum."""
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    stacked = _eager_norm(stacked)
    weights = (stacked @ queries.float().T * HIDDEN**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def bench_norm(tokens: int, args) -> None:
    for label, rows, width, dtype in (
        ("message-gate norm, fp32", tokens, HIDDEN, torch.float32),
        ("value-head norm, bf16", tokens * KV_HEADS, HEAD_DIM, torch.bfloat16),
    ):
        x = torch.randn(rows, width, device="cuda", dtype=dtype, requires_grad=True)
        size = x.element_size()
        need = rows * width * size * 2 + rows * width * size * 3  # forward: x in, y out; backward: x, dy in, dx out
        _line(
            f"{tokens:>6} {label}",
            _times(lambda x=x: _eager_norm(x), [x]),
            _times(lambda x=x: unweighted_rms_norm(x, EPS), [x]),
            need_bytes=need,
            peak_tbps=args.peak_tbps,
        )


def bench_residual(tokens: int, args) -> None:
    for label, queries in (("block residual, 1 query", 1), ("block residual, 3 queries", 3), ("message read", 4)):
        blocks = torch.randn(1, tokens, BLOCKS, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        partial = torch.randn(1, tokens, HIDDEN, device="cuda", requires_grad=True)
        query = torch.randn(queries, HIDDEN, device="cuda")
        leaves = [blocks, partial]
        block_bytes, partial_bytes, out_bytes = blocks.numel() * 2, partial.numel() * 4, tokens * queries * HIDDEN * 4
        # Forward: blocks and partial in, out out; backward: blocks, partial, dout in, dblocks and dpartial out.
        need = (block_bytes + partial_bytes + out_bytes) + (2 * block_bytes + 2 * partial_bytes + out_bytes)
        _line(
            f"{tokens:>6} {label}, {BLOCKS} blocks",
            _times(lambda: _matmul_residual(blocks, partial, query), leaves),
            _times(lambda: attention_residual(blocks, partial, query, EPS, SLOTS), leaves),
            need_bytes=need,
            peak_tbps=args.peak_tbps,
        )


def bench_attention(tokens: int, args) -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)

    def rand(*shape):
        return (torch.randn(*shape, device="cuda", generator=generator) * 0.5).to(torch.bfloat16).requires_grad_()

    query = rand(1, HEADS, tokens, HEAD_DIM)
    key, value = rand(1, KV_HEADS, tokens, HEAD_DIM), rand(1, KV_HEADS, tokens, HEAD_DIM)
    bias = rand(1, tokens, HEADS, REL_EXTENT).transpose(1, 2)
    sinks = rand(1, HEADS, tokens, 1)
    leaves = [query, key, value, bias]
    for kind, window in (("sliding", WINDOW), ("full", None)):
        keys = min(tokens, WINDOW) if window else (tokens + 1) / 2
        # QK^T and PV forward, 2.5 times that backward: 3.5 x 4 x heads x queries x keys x head_dim.
        need = 3.5 * 4 * HEADS * tokens * keys * HEAD_DIM

        def attend(window=window):
            return flex.inkling2_relative_flex_attention(
                None, query, key, value, None, HEAD_DIM**-0.5, sliding_window=window, position_bias=bias, sinks=sinks
            )[0]

        _line(f"{tokens:>6} {kind} attention, Triton kernel", None, _times(attend, leaves), need_flops=need,
              peak_tflops=args.peak_tflops)  # fmt: skip
        for tiles, options in TILE_SWEEP.items():
            flex._KERNEL_OPTIONS = options
            try:
                with mock.patch.object(flex, "_uses_relative_attention_kernel", return_value=False):
                    times = _times(attend, leaves)
            except Exception as error:  # noqa: BLE001  a tile the device cannot hold is a result, not a stop
                print(
                    f"{tokens:>6} {kind} attention, flex tiles {tiles:<10} failed: {type(error).__name__}", flush=True
                )
                continue
            _line(f"{tokens:>6} {kind} attention, flex tiles {tiles}", None, times, need_flops=need,
                  peak_tflops=args.peak_tflops)  # fmt: skip
    flex._KERNEL_OPTIONS = TILE_SWEEP["toolkit"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 16384])
    parser.add_argument("--peak-tbps", type=float, default=4.8, help="device HBM bandwidth, TB/s (H200: 4.8)")
    parser.add_argument("--peak-tflops", type=float, default=989.0, help="device dense bf16 peak, TFLOP/s (H200: 989)")
    parser.add_argument("--skip-attention", action="store_true")
    args = parser.parse_args()
    # Each tile set is its own compiled graph; past the default limit dynamo would fall back to eager and time that.
    torch._dynamo.config.recompile_limit = 64
    print(f"{torch.cuda.get_device_name()}: forward/forward+backward ms per call", flush=True)
    for tokens in args.tokens:
        bench_norm(tokens, args)
        bench_residual(tokens, args)
        if not args.skip_attention:
            bench_attention(tokens, args)


if __name__ == "__main__":
    main()
