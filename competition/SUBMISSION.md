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

## Limits

Inkling 2 only, measured on Inkling-2-Mini and on H200 only. No memory saving: peak memory stays about the base's,
and 32k fits on neither side. The CUDA graphs cover only layers that train LoRA adapters alone, at most 2048 tokens
a row, so the gain falls from 3.7x at 1k batch 1 to 1.5x at 4k batch 1. The kernels are numerically different from
the stock path, not bitwise; each GPU test bounds a kernel's error against float64 next to the stock path's own.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mrmammadov, 2026-12-07
