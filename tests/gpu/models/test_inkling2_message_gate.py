#!/usr/bin/env python
"""Inkling-2-Mini's message gate on its Triton kernels: the norms into the concatenation and the tanh-gated mix, forward
and backward, against an fp64 copy of upstream's form, no further from it than upstream's own at the same dtype, on
contiguous and stacked messages; the patched gate runs the kernels on CUDA only; the tiny Mini trains to upstream's
loss and gradients under reentrant checkpointing; and after the load-time warm-up no step compiles a kernel."""

import copy
from unittest import mock

import torch

from halo.kernels import gated_residual as kernels
from halo.kernels.gated_residual import message_gate_mix, message_gate_norms
from halo.models import kernel_warmups
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_message_gates
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
EPS = 1e-6
NAME = "inkling2_loop_text"
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what upstream's form loses at the same
# dtype against fp64, whichever is larger; the dtype is the norms' store, the down projection's.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed gate must miss the same bound by.
CONTROL_MARGIN = 10.0
# Mini's width, a width off the 512 tile, one past it, and a single row; each against a stacked and a lone message.
SHAPES = ((2, 19, 2304), (37, 300), (4, 1100), (1, 2304))
MODEL_FP32_LOSS_TOL = 1e-5
MODEL_FP32_GRAD_TOL = 1e-4
LENGTH = 48
# Triton specializes an integer argument on divisibility by 16, so 512 and 4096 are in beside the odd counts.
ROW_COUNTS = (1, 37, 512, 513, 2049, 4096, 4100)
_KERNEL_FUNCTIONS = (
    kernels._gate_norm_fwd_kernel,
    kernels._gate_norm_bwd_kernel,
    kernels._gate_mix_fwd_kernel,
    kernels._gate_mix_bwd_kernel,
)


def _norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)


def _eager_norms(hidden, message, eps, dtype):
    """Upstream's ``cat([norm(hidden), norm(message)]).to(dtype)``; fp64 stays fp64."""
    normed = torch.cat([_norm(hidden), _norm(message)], dim=-1)
    return normed if hidden.dtype == torch.float64 else normed.to(dtype)


def _eager_mix(forget, gain, hidden, message):
    return (1 - torch.tanh(forget)) * hidden + torch.tanh(gain) * message


def _as_stacked(message: torch.Tensor) -> torch.Tensor:
    """``message`` read as Mini reads its messages: one of four stacked per position, a row stride of four widths."""
    stacked = torch.stack([message] * 4, dim=-2).unbind(-2)[2]
    assert stacked.stride(-2) == 4 * message.shape[-1], "premise: the message is read strided"
    return stacked


def _vjp(norms, mix, inputs, cotangents, dtype, stacked: bool):
    """Both outputs of the gate's two halves and the gradients of ``(hidden, message, forget, gain)``."""
    inputs = [x.detach().clone().requires_grad_() for x in inputs]
    hidden, message, forget, gain = inputs
    message = _as_stacked(message) if stacked else message
    outs = (norms(hidden, message, EPS, dtype), mix(forget, gain, hidden, message))
    torch.autograd.backward(outs, [c.to(o.dtype) for c, o in zip(cotangents, outs, strict=True)])
    return [o.detach() for o in outs] + [x.grad for x in inputs]


def _inputs(shape: tuple[int, ...]):
    """fp32 ``(hidden, message, forget, gain)`` and the two outputs' cotangents."""
    generator = torch.Generator(device=DEV).manual_seed(shape[-1] * len(shape))
    hidden = torch.randn(shape, generator=generator, device=DEV) * 3
    hidden.view(-1, shape[-1])[0] = 0  # An all-padding row: rsqrt(eps), and a finite gradient.
    message = torch.randn(shape, generator=generator, device=DEV) * 2
    forget, gain = (torch.randn(shape, generator=generator, device=DEV) for _ in range(2))
    cotangents = (
        torch.randn(*shape[:-1], 2 * shape[-1], generator=generator, device=DEV),
        torch.randn(shape, generator=generator, device=DEV),
    )
    return (hidden, message, forget, gain), cotangents


def _worst(candidate, reference) -> float:
    return max(fro_rel_err(c, r) for c, r in zip(candidate, reference, strict=True) if r.norm() > 0)


def _errors(shape, stacked, dtype, norms=message_gate_norms, mix=message_gate_mix):
    inputs, cotangents = _inputs(shape)
    reference = _vjp(_eager_norms, _eager_mix, [x.double() for x in inputs], cotangents, torch.float64, stacked)
    stock = _worst(_vjp(_eager_norms, _eager_mix, inputs, cotangents, dtype, stacked), reference)
    fused = _worst(_vjp(norms, mix, inputs, cotangents, dtype, stacked), reference)
    return fused, max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)


def check_kernels_match_fp64_no_worse_than_upstream() -> None:
    for dtype in FLOORS:
        for shape in SHAPES:
            for stacked in (True, False):
                fused, bound = _errors(shape, stacked, dtype)
                assert fused <= bound, f"{shape} stacked={stacked} {dtype}: {fused:.2e} > {bound:.2e}"


def check_negative_controls_fail() -> None:
    shape, dtype = SHAPES[0], torch.bfloat16
    fused, bound = _errors(shape, True, dtype)
    assert fused <= bound

    def lost_mix_gradient(ctx, grad_out):
        return tuple(torch.zeros(ctx.shape, device=DEV) for _ in range(4))

    def lost_norm_gradient(ctx, grad_out):
        return torch.zeros(ctx.shape, device=DEV), torch.zeros(ctx.shape, device=DEV), None, None

    controls = {
        "a lost mix backward": mock.patch.object(kernels._MessageGateMix, "backward", lost_mix_gradient),
        "a lost norm backward": mock.patch.object(kernels._MessageGateNorms, "backward", lost_norm_gradient),
    }
    for label, patch in controls.items():
        with patch:
            broken, _ = _errors(shape, True, dtype)
        assert broken > CONTROL_MARGIN * bound, f"{label} scored {broken:.2e} against {bound:.2e}"

    def swapped_gates(forget, gain, hidden, message):
        return message_gate_mix(gain, forget, hidden, message)

    broken, _ = _errors(shape, True, dtype, mix=swapped_gates)
    assert broken > CONTROL_MARGIN * bound, f"swapped gates scored {broken:.2e} against {bound:.2e}"


def _model():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[NAME])
    excite_messages(model)
    return model.to(DEV)


def _find_gate(model):
    return next(m for m in model.modules() if isinstance(m, family.inkling2_loop_modeling.Inkling2LoopMessageGate))


def check_the_gate_runs_the_kernels_on_cuda_only() -> None:
    gate = _find_gate(_model())
    (hidden, message, _, _), _ = _inputs((2, 7, gate.down_proj.weight.shape[-1] // 2))
    message = _as_stacked(message)
    with (
        mock.patch.object(family, "message_gate_norms", wraps=message_gate_norms) as norms,
        mock.patch.object(family, "message_gate_mix", wraps=message_gate_mix) as mix,
    ):
        out = gate(hidden, message)
        assert norms.call_count == mix.call_count == 1, "a CUDA input did not run the kernels"
        cpu_gate = copy.deepcopy(gate).cpu()
        torch.testing.assert_close(out.cpu(), cpu_gate(hidden.cpu(), message.cpu()), rtol=1e-5, atol=1e-5)
        gate(hidden[:0], message[:0])
        assert norms.call_count == mix.call_count == 1, "a CPU or empty input ran the kernels"


def _loss_and_grads(model, input_ids, *, kernel: bool):
    """One step's loss and gradients, every message gate on the kernels or on upstream's form; in kernel mode each gate
    call must have run them, so a silent fallback cannot make the two agree."""
    model.zero_grad(set_to_none=True)
    norms, mix = (message_gate_norms, message_gate_mix) if kernel else (_eager_norms, _eager_mix)
    with (
        mock.patch.object(family, "message_gate_norms", wraps=norms) as norm_calls,
        mock.patch.object(family, "message_gate_mix", wraps=mix) as mix_calls,
    ):
        loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        loss.backward()
    assert norm_calls.call_count == mix_calls.call_count > 0, "no message gate reached the patched forward"
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.item(), grads


def check_model_matches_upstream_under_reentrant_checkpointing() -> None:
    model = _model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    input_ids = torch.randint(3, 500, (2, LENGTH), device=DEV, generator=torch.Generator(device=DEV).manual_seed(1))
    stock_loss, stock = _loss_and_grads(model, input_ids, kernel=False)
    loss, grads = _loss_and_grads(model, input_ids, kernel=True)
    assert abs(loss - stock_loss) <= MODEL_FP32_LOSS_TOL * abs(stock_loss), (loss, stock_loss)
    assert grads.keys() == stock.keys()
    assert any("_message_gate." in n for n in grads), "premise: the message gates take a gradient"
    worst = max(fro_rel_err(grads[n], g) for n, g in stock.items() if g.norm() > 0)
    log(f"  {NAME}: loss {loss:.6f} vs {stock_loss:.6f}, worst gradient gap {worst:.2e}")
    assert worst < MODEL_FP32_GRAD_TOL, f"{NAME}: {worst:.2e}"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def check_no_compile_after_the_warm_up() -> None:
    model = _model().to(torch.bfloat16)
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    kernel_warmups.register_kernel_warmup(warm_message_gates)
    kernel_warmups.warm_registered_kernels(model)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    for rows in ROW_COUNTS[:3]:
        input_ids = torch.randint(3, 500, (1, rows + 1), device=DEV)
        model(input_ids=input_ids, labels=input_ids, use_cache=False).loss.backward()
    width = model.config.get_text_config().hidden_size
    for rows in ROW_COUNTS:
        for stacked in (True, False):
            _vjp(message_gate_norms, message_gate_mix, *_inputs((rows, width)), torch.bfloat16, stacked)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


def check_a_missing_warm_up_is_caught_by_the_count() -> None:
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    _vjp(message_gate_norms, message_gate_mix, *_inputs((37, 300)), torch.bfloat16, True)
    assert _compiled_binaries() > 0


@gpu_test_main(exact_world_size=1, prefix="inkling2_message_gate", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_fp64", check_kernels_match_fp64_no_worse_than_upstream)
    record_check(checks, "negative_controls", check_negative_controls_fail)
    record_check(checks, "cuda_only", check_the_gate_runs_the_kernels_on_cuda_only)
    record_check(checks, "model", check_model_matches_upstream_under_reentrant_checkpointing)
    record_check(checks, "no_compile_after_warm_up", check_no_compile_after_the_warm_up)
    record_check(checks, "missing_warm_up_compiles", check_a_missing_warm_up_is_caught_by_the_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
