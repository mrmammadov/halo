# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal (every GPU job ran on Modal; see the writeup's Platforms used)
- Team lead: @mrmammadov
- Branch of the public fork that holds the final code: `submit/opt-inkling` on https://github.com/mrmammadov/halo

## What changed and why

Inkling-2-Mini runs many small, unfused operations per layer, three times over in its looped middle layers, so a
LoRA step spends most of its time on kernel launches and memory round trips. We replace those chains with Triton
kernels, each held to a float64 reference: relative attention with Hopper tiles, the attention residuals, the
weightless RMS norm, the message gates' norms and tanh mix, the per-head L2 clip, the experts' softcapped SwiGLU, the
output gate and the short convolution. AdamWBF16 also takes its multi-tensor launch on sm_90. Decoder layers that
train only LoRA adapters replay as CUDA graphs when a micro-batch holds at most 2,048 tokens, which removes most of
the launch overhead at short sequences. The code is in `halo/kernels/`, `halo/models/families/inkling2.py`,
`halo/models/families/inkling2_layer_graphs.py`, `halo/models/attention/inkling2_relative_flex.py` and
`halo/optimizers/adamw_bf16.py`, with no config key, trainer or kit file changed.

## Result

Geometric mean over the row's points: **1.987x**, from 2,471.7 to 4,910.1 tokens/s/GPU. One H200, Inkling-2-Mini LoRA
SFT, row `inkling2-mini-sft-lora-1gpu`, seed 42, 25 steps a launch, 3 repeats a side, base `4a6c0a60`, measured
with the unmodified kit. Every point is outside the noise margin and passes every loss check.

| Point | Base tok/s | Head tok/s | Speedup | Mean loss shift |
|---|---|---|---|---|
| seq 1k, batch 1 | 1,252.3 | 3,279.7 | 2.62x | 0.02% |
| seq 1k, batch 16 | 2,712.0 | 6,226.5 | 2.30x | 0.01% |
| seq 2k, batch 1 | 2,192.1 | 4,167.7 | 1.90x | 0.04% |
| seq 2k, batch 8 | 2,879.5 | 5,881.0 | 2.04x | 0.02% |
| seq 4k, batch 1 | 2,699.2 | 4,392.0 | 1.63x | 0.05% |
| seq 4k, batch 5 | 2,911.7 | 5,682.4 | 1.95x | 0.02% |
| seq 8k, batch 1 | 2,755.3 | 5,051.5 | 1.83x | 0.06% |
| seq 8k, batch 2 | 2,828.0 | 5,338.9 | 1.89x | 0.02% |
| seq 16k, batch 1 (also its largest batch) | 2,622.7 | 4,923.7 | 1.88x | 0.00% |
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

Every difference below is a rounding difference with the same formula; only the CUDA graphs are bit-identical.

- **Triton kernels:** weightless RMS norm, attention residuals, message-gate norms and tanh mix, per-head q/k L2
  clip, experts' softcapped SwiGLU, sigmoid output gate and frozen short convolution. Each GPU test holds a kernel's
  error against float64 to the larger of a floor and a multiple of the stock path's own error at the same dtype:
  1.5x with a 2e-3 bf16 floor, and 2x with a 4e-3 floor for the SwiGLU and the output gate. The short convolution
  has fixed bands, 8e-3 forward and 2e-2 gradient in bf16.
- **Relative attention on our kernel in place of FlexAttention:** another summation order, exp2 in the backward, and
  no bias work at or past the 1,024-distance extent, where the model adds no bias. Its test holds every output and
  gradient to the larger of 2e-2 and 1.5x FlexAttention's own bf16 error against an fp32 FlexAttention run.
- **AdamWBF16 multi-tensor launch on sm_90:** the launch Halo already uses on B200 and B300, which Halo's docs check
  bit for bit against one tensor per launch.
- **CUDA graphs, bit-identical on the real model:** in full training runs of Inkling-2-Mini with graphs on and off,
  every LoRA gradient's sha256 matched over steps 1–3, and every loss and gradient norm matched bit for bit over all
  25 steps, at 1k and 2k. A recording keeps a broadcast input (the uncached relative
  distance's zero-stride stand-in) a broadcast, so attention off `inkling2_relative_flex` rebuilds the real distances
  in a replay too; `tests/gpu/models/test_inkling2_layer_graphs.py` holds the tiny models' graphed and eager steps
  together. The judged rerun point (1k x16) runs no graphs. They cost memory: with graphs on, peak allocated rises from 53.6 to 74.7 GiB at 1k x1 and from 58.0 to
  98.6 GiB at 2k x1. `HALO_INKLING2_LAYER_GRAPHS=0` turns them off, and `HALO_INKLING2_LAYER_GRAPH_MAX_TOKENS`
  (default 2048) sets the cap.
- **End to end:** step-1 loss within 0.35% of the base (limit 1%), mean loss within 0.06% (limit 0.5%) and step-1
  gradient norm within 9% (0.512 against 0.557 at 1k x1, within 5% elsewhere), all in
  `competition/results/result.json`.
- **Unchanged:** config keys (the two environment switches above are the only new knobs), trainer, data path,
  benchmark kit and row files. A bitwise tool such as `verify-ep`'s GPU tier flags each fused kernel above.

## Limits

Inkling 2 only, measured on Inkling-2-Mini on H200. The graphs run only when a micro-batch holds at most 2,048 tokens
(1k x1 and 2k x1), so the gain falls from 2.6x at 1k x1 to 1.6x at 4k x1. They add up to 41 GiB at those two points,
while every largest-batch point peaks lower than the base, by up to 18 GiB. 32k fits on neither side.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mrmammadov, 2026-12-07
