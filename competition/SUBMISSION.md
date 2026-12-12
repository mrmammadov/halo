# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: <!-- to fill -->
- Team lead: @mrmammadov
- Branch of the public fork that holds the final code: <!-- to fill -->

## What changed and why

Inkling-2-Mini runs many small, unfused operations per layer, three times over in its looped middle layers, so a
LoRA step spends most of its time on kernel launches and memory round trips. We replace those chains with Triton
kernels, each held to a float64 reference: relative attention with Hopper tiles and exp2, the attention residuals,
the weightless RMS norm, the message gates' norms and tanh mix, the per-head L2 clip, the experts' softcapped
SwiGLU, the output gate and the short convolution; AdamWBF16 also takes its multi-tensor launch on sm_90. Layers
that train only LoRA adapters replay as CUDA graphs up to 2048 tokens a row, which removes most of the launch
overhead at short sequences. The changes live in `halo/kernels/` and `halo/models/families/inkling2.py`; no config
key, trainer or kit file changes.

## Result

Geometric mean over the row's points: 2,334.3 → 4,802.7 tokens/s/GPU, **2.057x**. One H200, Inkling-2-Mini LoRA
SFT, row `inkling2-mini-sft-lora-1gpu`, seed 42, 25 steps a launch, 3 repeats a side, base `4a6c0a60`, measured
with the unmodified kit. Every point is outside the noise margin and passes every loss check.

| Point | Base tok/s | Head tok/s | Speedup | Mean loss shift |
|---|---|---|---|---|
| seq 1k, batch 1 | 860.7 | 3,195.7 | 3.71x | 0.02% |
| seq 1k, batch 16 | 2,698.7 | 6,155.5 | 2.28x | 0.01% |
| seq 2k, batch 1 | 2,027.7 | 4,118.1 | 2.03x | 0.04% |
| seq 2k, batch 8 | 2,868.3 | 5,833.7 | 2.03x | 0.02% |
| seq 4k, batch 1 | 2,618.0 | 4,004.7 | 1.53x | 0.05% |
| seq 4k, batch 5 | 2,895.2 | 5,619.3 | 1.94x | 0.02% |
| seq 8k, batch 1 | 2,732.8 | 4,955.5 | 1.81x | 0.06% |
| seq 8k, batch 2 | 2,815.2 | 5,280.5 | 1.88x | 0.02% |
| seq 16k, batch 1 (also its largest batch) | 2,612.3 | 4,885.5 | 1.87x | 0.00% |
| seq 32k | does not fit | does not fit | – | – |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x16
```

One GPU; measured on H200, on the public `hopper-1.3.0` image; about 5 minutes from an empty cache, model download and data build included. The full sweep is
`compare.py run inkling2-mini-sft-lora-1gpu --base 4a6c0a60420262c1da8de11b32277a0d1bc1581b` at 3 repeats.

## What it builds on

Nothing beyond Halo itself.

## Differences from the base

Nothing is bit-identical to the base except where stated; every difference below is a rounding difference, not a
change of formula.

- **Triton kernels, not bit-identical:** weightless RMS norm, attention residuals, message-gate norms and tanh mix,
  per-head q/k L2 clip, experts' softcapped SwiGLU, sigmoid output gate, frozen short convolution. Each GPU test holds
  the kernel's error against float64 to at most 1.5x (2x for the SwiGLU, output gate and fused-module checks) the stock
  path's own error at the same dtype, or a floor (2e-3 bf16; 4e-3 for the SwiGLU and output gate), whichever is larger.
  The short convolution has fixed bands (bf16: 8e-3 forward, 2e-2 gradient).
- **Relative attention on our kernel instead of FlexAttention:** another summation order, exp2 in the backward, no
  bias work at or past the 1,024-distance extent, where the model adds no bias. Its test holds every output and
  gradient to at most 1.5x FlexAttention's own bf16 error against an fp32 FlexAttention run, or 2e-2.
- **AdamWBF16 multi-tensor launch on sm_90:** the same launch Halo already uses on B200/B300, which Halo's docs check
  bit for bit against one tensor per launch.
- **Per-layer CUDA graphs: bit-identical.** Every LoRA gradient's sha256 matched with graphs on and off, steps 1–3,
  at 1k and 2k. They cost memory: peak allocated at 1k x1 53.6 → 75.5 GiB, at 2k x1 58.0 → 101.6 GiB. At every
  largest-batch point peak memory falls (e.g. 4k x5 136.6 → 118.3 GiB). `HALO_INKLING2_LAYER_GRAPHS=0` turns them off;
  `HALO_INKLING2_LAYER_GRAPH_MAX_TOKENS` (default 2048) sets the cap.
- **End to end:** step-1 loss within +0.35% of the base (limit ±1%), mean loss within 0.06% (limit 0.5%), step-1
  gradient norm within 9% (1k x1: 0.512 → 0.557; elsewhere within 5%). All in `competition/results/result.json`.
- **Not changed:** no config key (only the two environment switches above), trainer, data path, benchmark-kit or
  row file. A bitwise tool such as `verify-ep`'s GPU tier flags every fused kernel above by design.

## Limits

Inkling 2 only, measured on Inkling-2-Mini and on H200 only. The graphs add memory at batch 1 up to 2k (up to +44 GiB);
the largest-batch points use less than the base (up to 18 GiB less), yet 32k still fits on neither side. The CUDA graphs cover only layers that train LoRA adapters alone, at most 2048 tokens
a row, so the gain falls from 3.7x at 1k batch 1 to 1.5x at 4k batch 1. The kernels are numerically different from
the stock path, not bitwise (see the section above).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mrmammadov, 2026-12-07
