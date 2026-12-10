"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, the block and message attention residuals and the weightless RMS norm
each on one Triton kernel per direction (the residuals as plain matmuls off CUDA), the message gates' norms and mix on
two, and the per-head L2 clip on one per direction."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.attention_residual import attention_residual, warm_attention_residual_kernels
from halo.kernels.gated_residual import (
    message_gate_mix,
    message_gate_norms,
    unweighted_rms_norm,
    warm_message_gate_kernels,
    warm_unweighted_rms_norm_kernels,
)
from halo.kernels.inkling2_output_gate import sigmoid_gate, warm_sigmoid_gate_kernels
from halo.kernels.inkling2_short_conv import short_conv, warm_short_conv_kernels
from halo.kernels.inkling2_swiglu import softcapped_swiglu, warm_softcapped_swiglu_kernels
from halo.kernels.l2_clip import l2_clip, scaled_l2_clip, warm_l2_clip_kernels, warm_scaled_l2_clip_kernels
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.families.inkling2_layer_graphs import graphed_decoder_layer
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# The dtypes the weightless norm's kernel serves, and the message gate's norms store; any other runs upstream's form.
_NORM_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_KEY_VALUE_PROJECTIONS = (
    inkling2_modeling.Inkling2KeyValueProjection,
    inkling2_loop_modeling.Inkling2LoopKeyValueProjection,
)
_UNWEIGHTED_NORMS = (inkling2_modeling.Inkling2UnweightedRMSNorm, inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm)
# The dtypes the attention residual's kernel serves; any other input runs the matmul forward.
_RESIDUAL_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# The block residuals and Mini's message residuals. Off CUDA each normalizes an fp32 stack of hidden-width states.
_RESIDUALS = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
)
# The dtypes the L2 clip's kernel serves; any other input runs upstream's forward.
_L2_CLIP_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_L2_CLIPS = (inkling2_modeling.Inkling2L2Clip, inkling2_loop_modeling.Inkling2LoopL2Clip)
_SCALED_L2_CLIPS = (inkling2_modeling.Inkling2ScaledL2Clip, inkling2_loop_modeling.Inkling2LoopScaledL2Clip)
# The dtypes the experts' SwiGLU, the output gate and the short convolution's kernels serve; any other runs upstream's.
_FUSED_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_EXPERTS = (inkling2_modeling.Inkling2Experts, inkling2_loop_modeling.Inkling2LoopExperts)
_GATED_OUTPUT_PROJECTIONS = (
    inkling2_modeling.Inkling2GatedOutputProjection,
    inkling2_loop_modeling.Inkling2LoopGatedOutputProjection,
)
_SHORT_CONVOLUTIONS = (inkling2_modeling.Inkling2ShortConvolution, inkling2_loop_modeling.Inkling2LoopShortConvolution)

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_slots(config) -> int:
    """The finished blocks a residual can see plus its partial one: a block per ``n_layers_per_attn_res_block`` layers,
    the embedding's and the one a boundary layer closes. One value per model, so every call shares one binary."""
    return config.num_hidden_layers // config.n_layers_per_attn_res_block + 2


def _uses_residual_kernel(block_states: torch.Tensor, partial_block_states: torch.Tensor) -> bool:
    return (
        block_states.is_cuda
        and partial_block_states.is_cuda
        and block_states.dtype in _RESIDUAL_KERNEL_DTYPES
        and partial_block_states.dtype in _RESIDUAL_KERNEL_DTYPES
        and partial_block_states.numel() > 0
    )


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states. On CUDA one Triton kernel each way, which never builds the
    normalized fp32 stack; elsewhere two matmuls and a softmax over the blocks. Under SDPA the memory-efficient kernel's
    backward holds a gradient tile of a whole query block per position, three times the matmuls' peak at
    Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family, the same two
    matmuls."""
    if _uses_residual_kernel(block_states, partial_block_states):
        hidden_size = self.query.shape[-1]
        return attention_residual(
            block_states,
            partial_block_states,
            self.query.view(-1, hidden_size),
            self.norm.eps,
            _block_slots(self.config),
        ).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _residual_layouts(model: nn.Module) -> set[tuple[torch.device, int, int, int]]:
    """``(device, width, queries per call, block slots)`` of each attention residual of ``model``: a block residual's
    ``[hidden]`` or ``[queries, hidden]`` query, or a message residual's ``[loop layers, 4, hidden]`` one per layer."""
    return {
        (
            module.query.device,
            module.query.shape[-1],
            module.query.shape[-2] if module.query.dim() > 1 else 1,
            _block_slots(module.config),
        )
        for module in model.modules()
        if isinstance(module, _RESIDUALS)
    }


def warm_attention_residuals(model: nn.Module) -> None:
    """Compile the attention residual's kernels for every query count, width and slot count of ``model``'s CUDA
    residuals, the blocks and the partial block each at the run dtype or fp32 (a looped layer hands fp32 hidden states
    on). Rank-local, no collective."""
    run_dtype = model.get_input_embeddings().weight.dtype
    dtypes = sorted({run_dtype, torch.float32}, key=str)
    for device, width, n_queries, slots in sorted(_residual_layouts(model), key=str):
        if device.type != "cuda":
            continue
        for block_dtype in dtypes:
            for partial_dtype in dtypes:
                warm_attention_residual_kernels(device, block_dtype, partial_dtype, width, n_queries, slots)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``, its norms and its tanh-gated mix one Triton kernel
    each way on CUDA. Upstream runs the two gate projections on fp32 inputs against the weights it pins to fp32,
    which the run dtype casts."""
    hidden_states, message = hidden_states.float(), message.float()
    gate_dtype = self.down_proj.weight.dtype
    fused = hidden_states.is_cuda and gate_dtype in _NORM_KERNEL_DTYPES and hidden_states.numel() > 0
    if fused:
        gate_hidden_states = message_gate_norms(hidden_states, message, self.norm.eps, gate_dtype)
    else:
        gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1).to(gate_dtype)
    gate_hidden_states = self.down_proj(gate_hidden_states).float()
    forget_gate = _gate_projection(self.forget_gate_proj, gate_hidden_states)
    message_gate = _gate_projection(self.message_gate_proj, gate_hidden_states)
    if fused:
        return message_gate_mix(forget_gate, message_gate, hidden_states, message)
    return (1 - torch.tanh(forget_gate)) * hidden_states + torch.tanh(message_gate) * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    if _uses_residual_kernel(block_states, partial_block_states):
        return attention_residual(
            block_states, partial_block_states, self.query[loop_layer_idx], self.norm.eps, _block_slots(self.config)
        )
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _unweighted_rms_norm_forward(upstream):
    """Upstream's ``x * rsqrt(mean(x^2) + eps)`` in fp32, stored in the input dtype, as one kernel each way; off CUDA, at
    another dtype or on an empty input, upstream's own forward."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not hidden_states.is_cuda or hidden_states.dtype not in _NORM_KERNEL_DTYPES or not hidden_states.numel():
            return upstream(self, hidden_states)
        return unweighted_rms_norm(hidden_states, self.eps)

    return forward


def _unweighted_norm_layouts(model: nn.Module) -> set[tuple[torch.device, torch.dtype, int]]:
    """``(device, dtype, width)`` of each weightless norm call ``model`` makes: a value projection's heads at its
    weight's dtype, and the residuals' fp32 hidden-width states."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, _KEY_VALUE_PROJECTIONS) and isinstance(module.norm, _UNWEIGHTED_NORMS):
            weight = module.linear.weight
            layouts.add((weight.device, weight.dtype, module.head_dim))
        elif isinstance(module, _RESIDUALS):
            layouts.add((module.query.device, torch.float32, module.query.shape[-1]))
    return layouts


def warm_unweighted_rms_norms(model: nn.Module) -> None:
    """Compile the weightless norm's kernels for every call ``model``'s CUDA modules make. Rank-local, no collective."""
    for device, dtype, width in sorted(_unweighted_norm_layouts(model), key=str):
        if device.type == "cuda" and dtype in _NORM_KERNEL_DTYPES:
            warm_unweighted_rms_norm_kernels(device, dtype, width)


def warm_message_gates(model: nn.Module) -> None:
    """Compile the message gate's kernels for every CUDA message gate of ``model``. Rank-local, no collective."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate):
            weight = module.down_proj.weight
            layouts.add((weight.device, weight.dtype, weight.shape[-1] // 2))
    for device, dtype, width in sorted(layouts, key=str):
        if device.type == "cuda" and dtype in _NORM_KERNEL_DTYPES:
            warm_message_gate_kernels(device, dtype, width)


def _runs_clip_kernel(hidden_states: torch.Tensor) -> bool:
    """Whether the clip's kernel serves this call: CUDA, at a dtype it compiles for, on ``[batch, seq, heads,
    head_dim]`` states it has some of."""
    return (
        hidden_states.is_cuda
        and hidden_states.dim() == 4
        and hidden_states.dtype in _L2_CLIP_KERNEL_DTYPES
        and hidden_states.numel() > 0
    )


def _l2_clip_forward(upstream):
    """Upstream's ``h * min(threshold / (|h| + 1e-6), 1)`` per head vector in fp32, stored in the input dtype, as one
    kernel each way; off CUDA, at another dtype or on an empty input, upstream's own forward."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not _runs_clip_kernel(hidden_states):
            return upstream(self, hidden_states)
        return l2_clip(hidden_states, self.threshold)

    return forward


def _scaled_l2_clip_forward(upstream):
    """The same clip of ``hidden_states * scale``, with the product formed in fp32 from the states' and the scale's own
    dtypes, as upstream forms it; the same fall-back to upstream's forward."""

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if not _runs_clip_kernel(hidden_states):
            return upstream(self, hidden_states, position_ids)
        return scaled_l2_clip(hidden_states, self.scale, self.threshold)

    return forward


def _l2_clip_layouts(model: nn.Module) -> set[tuple[torch.device, torch.dtype, int]]:
    """``(device, dtype, head_dim)`` of each L2 clip call ``model`` makes: a projection's heads off its weight, at the
    weight's dtype, except behind a log-scaled wrapper, which casts the states to fp32 before the clip."""
    layouts = set()
    for owner in model.modules():
        norm = getattr(owner, "norm", None)
        inner = getattr(norm, "l2_clip", None)
        if not isinstance(norm, _L2_CLIPS + _SCALED_L2_CLIPS) and not isinstance(inner, _L2_CLIPS):
            continue
        weight = owner.linear.weight
        head_dim = getattr(owner, "head_dim", None) or owner.proj.shape[0]
        layouts.add((weight.device, torch.float32 if isinstance(inner, _L2_CLIPS) else weight.dtype, head_dim))
    return layouts


def warm_l2_clips(model: nn.Module) -> None:
    """Compile the L2 clip's kernels for every call ``model``'s CUDA modules make. Rank-local, no collective."""
    for device, dtype, head_dim in sorted(_l2_clip_layouts(model), key=str):
        if device.type == "cuda" and dtype in _L2_CLIP_KERNEL_DTYPES:
            warm_l2_clip_kernels(device, dtype, head_dim)
            warm_scaled_l2_clip_kernels(device, dtype, head_dim)


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer. The
    call runs through its captured CUDA graph where one serves it."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return graphed_decoder_layer(self, upstream, args, kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        lags = torch.arange(1, kernel_size, device=positions.device)[:, None]
        crossing = (positions < lags) & (index >= lags)
        taps = []
        # One device read-back decides a one-document row, where each lag's nonzero would read back on its own.
        if bool(crossing.any()):
            for lag, row in enumerate(crossing, start=1):
                tokens = torch.nonzero(row).squeeze(-1)
                if tokens.numel():
                    taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _runs_short_conv_kernel(convolution, hidden_states, cache, conv_mask, kwargs) -> bool:
    """Whether a call is the training path the kernel computes: CUDA, no cache, no padding mask, no ``seq_idx``, and a
    frozen weight, as LoRA leaves it."""
    return (
        hidden_states.is_cuda
        and hidden_states.dtype in _FUSED_KERNEL_DTYPES
        and hidden_states.numel() > 0
        and cache is None
        and conv_mask is None
        and kwargs.get("seq_idx") is None
        and not convolution.conv1d.weight.requires_grad
    )


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps and _runs_short_conv_kernel(self, hidden_states, cache, conv_mask, kwargs):
            return short_conv(hidden_states, self.conv1d.weight.squeeze(1))
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


def _packed_gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor | None:
    """The contiguous ``[rows, 2 * intermediate]`` projection ``gate`` and ``up`` are the two halves of, as both the
    experts' ``chunk`` and the EP layer's split leave them, or ``None``."""
    base = gate._base
    if base is None or up._base is not base or base.dim() != 2 or not base.is_contiguous():
        return None
    width = gate.shape[-1]
    if base.shape[-1] != 2 * width or gate.shape != up.shape or gate.shape[0] != base.shape[0]:
        return None
    if gate.data_ptr() != base.data_ptr() or up.data_ptr() != base.data_ptr() + width * base.element_size():
        return None
    return base


def _softcapped_swiglu_forward(upstream):
    """Upstream's softcapped SwiGLU as one kernel each way over the packed projection its halves came from, so the
    backward writes one ``gate_up``-shaped gradient with no concatenation; any other call runs upstream's own."""

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gate_up = _packed_gate_up(gate, up) if gate.is_cuda and gate.dtype in _FUSED_KERNEL_DTYPES else None
        if gate_up is None or not gate_up.numel():
            return upstream(self, gate, up)
        return softcapped_swiglu(gate_up, self.gate_softcap.softcap, self.up_softcap.softcap)

    return forward


def _gated_output_projection_forward(upstream):
    """Upstream's sigmoid gate on the attention output as one kernel each way, before the output linear; off CUDA or
    at another dtype, upstream's own."""

    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if not attn_output.is_cuda or attn_output.dtype not in _FUSED_KERNEL_DTYPES or not attn_output.numel():
            return upstream(self, attn_output, hidden_states)
        return self.linear(sigmoid_gate(attn_output, self.gate_proj(hidden_states)))

    return forward


def warm_fused_projections(model: nn.Module) -> None:
    """Compile the experts' SwiGLU, the output gate's and the short convolution's kernels for every call ``model``'s
    CUDA modules make. Rank-local, no collective."""
    swiglus, gates, convolutions = set(), set(), set()
    for module in model.modules():
        if isinstance(module, _EXPERTS):
            swiglus.add((module.down_proj.device, module.down_proj.dtype, module.intermediate_dim))
        elif isinstance(module, _GATED_OUTPUT_PROJECTIONS):
            gates.add((module.linear.weight.device, module.linear.weight.dtype))
        elif isinstance(module, _SHORT_CONVOLUTIONS) and not module.conv1d.weight.requires_grad:
            weight = module.conv1d.weight
            convolutions.add((weight.device, weight.dtype, weight.shape[0], module.conv_kernel_size))
    for device, dtype, intermediate in sorted(swiglus, key=str):
        if device.type == "cuda" and dtype in _FUSED_KERNEL_DTYPES:
            warm_softcapped_swiglu_kernels(device, dtype, intermediate)
    for device, dtype in sorted(gates, key=str):
        if device.type == "cuda" and dtype in _FUSED_KERNEL_DTYPES:
            warm_sigmoid_gate_kernels(device, dtype)
    for device, dtype, channels, kernel_size in sorted(convolutions, key=str):
        if device.type == "cuda" and dtype in _FUSED_KERNEL_DTYPES:
            warm_short_conv_kernels(device, dtype, channels, kernel_size)


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "l2_clip": cls("L2Clip").forward,
        "scaled_l2_clip": cls("ScaledL2Clip").forward,
        "unweighted_rms_norm": cls("UnweightedRMSNorm").forward,
        "softcapped_swiglu": cls("SoftcappedSwiGLU").forward,
        "gated_output_projection": cls("GatedOutputProjection").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(upstream["l2_clip"], ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        upstream["scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        upstream["unweighted_rms_norm"], ("self", "hidden_states"), "_unweighted_rms_norm_forward"
    )
    verify_upstream_parameters(upstream["softcapped_swiglu"], ("self", "gate", "up"), "_softcapped_swiglu_forward")
    verify_upstream_parameters(
        upstream["gated_output_projection"],
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward(upstream["l2_clip"]))
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward(upstream["scaled_l2_clip"]))
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward(upstream["unweighted_rms_norm"]))
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(cls("SoftcappedSwiGLU"), _softcapped_swiglu_forward(upstream["softcapped_swiglu"]))
    patch_layer_forward(
        cls("GatedOutputProjection"), _gated_output_projection_forward(upstream["gated_output_projection"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once, and the warm-ups of their Triton kernels."""
    register_kernel_warmup(warm_unweighted_rms_norms)
    register_kernel_warmup(warm_attention_residuals)
    register_kernel_warmup(warm_message_gates)
    register_kernel_warmup(warm_l2_clips)
    register_kernel_warmup(warm_fused_projections)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
