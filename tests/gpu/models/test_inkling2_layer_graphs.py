#!/usr/bin/env python
"""Inkling-2-Mini's decoder layers through their captured CUDA graphs: three bf16 training steps under reentrant
gradient checkpointing, from the same seed and weights with the feature off and on, agree step by step in loss and in
the LoRA adapters' gradients, and with it on the layer calls reached a recorded graph; a layer training base weights
runs eagerly."""

import torch
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling

from halo.env import env_pinned
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_layer_graphs import captured_layer_graph_count, layer_graph_count
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
DTYPE = torch.bfloat16
NAME = "inkling2_loop_text"
# Mini's layout at test scale: two looped layers over two attention-residual blocks, run three times.
CONFIG = {
    "num_hidden_layers": 6,
    "n_layers_per_attn_res_block": 2,
    "loop_layer_index_start": 2,
    "loop_layer_index_end": 4,
    "loop_num_passes": 3,
}
DECODER_LAYERS = (
    modeling.Inkling2LoopSlidingDecoderLayer,
    modeling.Inkling2LoopFullDecoderLayer,
    modeling.Inkling2LoopSlidingLoopDecoderLayer,
    modeling.Inkling2LoopFullLoopDecoderLayer,
)
STEPS = 3
SEQUENCE = 32
LEARNING_RATE = 0.02
# The run's adapters: LoRA on every attention projection's linear.
LORA_TARGETS = r".*self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear"
# A bf16 loss and gradient over three steps: a replay runs the same kernels in the same order, so only the bf16 band
# separates it from the eager path.
LOSS_TOL = 1e-2
GRAD_TOL = (2e-2, 1e-3)


def _model(*, adapters: bool) -> torch.nn.Module:
    """A tiny Mini at bf16 under reentrant checkpointing: with ``adapters``, a frozen base with LoRA on the attention
    projections, as the run trains it; without, every parameter frozen but the first and last layers'."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[NAME], overrides=CONFIG)
    excite_messages(model)
    model = model.to(device=DEV, dtype=DTYPE)
    model.requires_grad_(False)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    if not adapters:
        layers = [module for module in model.modules() if isinstance(module, DECODER_LAYERS)]
        for layer in (layers[0], layers[-1]):
            layer.requires_grad_(True)
        return model
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=LORA_TARGETS))
    # PEFT starts every B at zero, which leaves A without a gradient on the first step.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.02, generator=torch.Generator(device=DEV).manual_seed(len(name)))
    return model


def _training_run(*, enabled: bool, adapters: bool) -> tuple[list[float], dict[str, torch.Tensor], int, list[int]]:
    """Three steps from the same seed and weights: each step's loss, the first step's trainable gradients, and the layer
    graphs this run recorded, in all and per decoder layer. The first step's gradients come from identical weights; later steps' would also carry the
    rounding both runs' earlier updates compounded."""
    with env_pinned("HALO_INKLING2_LAYER_GRAPHS", "1" if enabled else "0"):
        recorded = captured_layer_graph_count()
        model = _model(adapters=adapters)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.SGD(parameters, lr=LEARNING_RATE)
        generator = torch.Generator(device=DEV).manual_seed(1)
        input_ids = torch.randint(3, 500, (1, SEQUENCE), generator=generator, device=DEV)
        losses, gradients = [], {}
        for _ in range(STEPS):
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
            loss.backward()
            if not gradients:
                gradients = {
                    name: parameter.grad.detach().clone()
                    for name, parameter in model.named_parameters()
                    if parameter.grad is not None
                }
            optimizer.step()
            losses.append(loss.item())
        per_layer = [layer_graph_count(module) for module in model.modules() if isinstance(module, DECODER_LAYERS)]
        return losses, gradients, captured_layer_graph_count() - recorded, per_layer


def check_the_graphs_match_the_eager_run_under_lora() -> None:
    eager_losses, eager_gradients, eager_graphs, _ = _training_run(enabled=False, adapters=True)
    graph_losses, graph_gradients, graphs, _ = _training_run(enabled=True, adapters=True)
    assert eager_graphs == 0, f"the run with the feature off captured {eager_graphs} graphs"
    assert graphs > 0, "the run with the feature on captured no graph, so every layer call ran eagerly"
    assert eager_losses[-1] != eager_losses[0], f"premise: the optimizer never moved the weights ({eager_losses})"
    log(f"  {NAME}: {graphs} layer graphs, losses {eager_losses} vs {graph_losses}")
    for step, (eager, graphed) in enumerate(zip(eager_losses, graph_losses, strict=True), start=1):
        assert abs(graphed - eager) <= LOSS_TOL * abs(eager), f"step {step} loss {graphed} against {eager}"
    assert eager_gradients.keys() == graph_gradients.keys(), "the two runs trained different parameters"
    assert all("lora_" in name for name in eager_gradients), "premise: only the adapters train"
    gaps = [
        fro_rel_err(graph_gradients[name], gradient)
        for name, gradient in eager_gradients.items()
        if gradient.norm() > 0
    ]
    log(f"  {NAME}: worst gradient gap {max(gaps, default=0.0):.2e}")
    for name, gradient in eager_gradients.items():
        torch.testing.assert_close(graph_gradients[name], gradient, rtol=GRAD_TOL[0], atol=GRAD_TOL[1], msg=name)


def check_a_trained_base_layer_runs_eagerly() -> None:
    """A layer training more than adapters is not a run the recordings are verified on, so none is recorded for the
    first and last layers, which train base weights; the frozen layers between them train nothing and are recorded."""
    _, gradients, graphs, per_layer = _training_run(enabled=True, adapters=False)
    assert gradients, "premise: the run trains something"
    assert per_layer[0] == 0 and per_layer[-1] == 0, (
        f"recordings per layer {per_layer}: a base-training layer recorded"
    )
    assert graphs > 0, "premise: the frozen layers between them were recorded"


@gpu_test_main(exact_world_size=1, prefix="inkling2_layer_graphs", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "graphs_match_eager_run_under_lora", check_the_graphs_match_the_eager_run_under_lora)
    record_check(checks, "trained_base_layer_runs_eagerly", check_a_trained_base_layer_runs_eagerly)
    return {"checks": checks}


if __name__ == "__main__":
    run()
