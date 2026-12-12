"""CUDA graphs for Inkling-2-Mini's decoder-layer calls: one recording per layer, call signature and grad mode,
replayed in place of the eager call inside the gradient checkpoint. The recording reads the layer's weights at the
addresses it captured, so LoRA adapters keep training in place, and the checkpoint's no-grad pass and its recompute
record apart."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from halo.env import env_flag, env_int
from halo.models.segment_markers import positions_restart

logger = logging.getLogger(__name__)

# ``HALO_INKLING2_LAYER_GRAPHS=0`` runs every decoder-layer call eagerly.
_GRAPHS_FLAG = "HALO_INKLING2_LAYER_GRAPHS"
# Above this many tokens per row the GPU work hides the launches, while each recording keeps its own activation pool.
_MAX_TOKENS_FLAG = "HALO_INKLING2_LAYER_GRAPH_MAX_TOKENS"
_DEFAULT_MAX_TOKENS = 2048
# Past this many recordings the captures cost more than the launches they save.
_MAX_GRAPHS = 512
# A call's first runs (allocator growth and any lazy initialization included) land outside its recording.
_CAPTURE_WARMUPS = 2
# The values a recording may bake beside its tensors.
_SCALARS = (bool, int, float, str)
# Set on a forward's ``position_ids``: whether its rows restart.
_RESTARTS_ATTR = "_inkling2_graph_restarts"

# Set on each decoder layer: its recordings by (grad mode, signature), and whether it trains adapters only. Held on the
# layer, not keyed by ``id()``, so a later model's layer never meets an earlier one's.
_GRAPHS_ATTR = "_inkling2_layer_graphs"
_ADAPTERS_ONLY_ATTR = "_inkling2_trains_adapters_only"

_recorded = 0
_budget_logged = False


def _live_tensors(args: tuple, kwargs: dict) -> list[torch.Tensor]:
    """The call's tensors, positionally then by keyword name."""
    return [value for value in (*args, *(kwargs[name] for name in sorted(kwargs))) if isinstance(value, torch.Tensor)]


def _is_broadcast(tensor: torch.Tensor) -> bool:
    return any(stride == 0 and size > 1 for size, stride in zip(tensor.shape, tensor.stride(), strict=True))


def _broadcast_source(tensor: torch.Tensor) -> torch.Tensor:
    """The elements a broadcast view reads: each zero-stride dimension of ``tensor`` cut to one."""
    return tensor.as_strided(
        [1 if stride == 0 else size for size, stride in zip(tensor.shape, tensor.stride(), strict=True)],
        tensor.stride(),
    )


def _static_copy(tensor: torch.Tensor, requires_grad: bool) -> torch.Tensor:
    """A recording's own copy of a call's tensor. A broadcast view stays one over a copy of the elements it reads:
    its zero strides carry meaning (the uncached relative distance's stand-in is read as one), which a dense copy
    would lose."""
    if not _is_broadcast(tensor):
        return tensor.detach().clone().requires_grad_(requires_grad)
    return _broadcast_source(tensor).detach().clone().requires_grad_(requires_grad).expand(tensor.shape)


def _static_call(args: tuple, kwargs: dict, tensors: list[torch.Tensor]) -> tuple[tuple, dict]:
    """``args`` and ``kwargs`` with each tensor leaf replaced by its recording's copy, in :func:`_live_tensors` order."""
    copies = iter(tensors)
    return (
        tuple(next(copies) if isinstance(value, torch.Tensor) else value for value in args),
        {name: next(copies) if isinstance(kwargs[name], torch.Tensor) else kwargs[name] for name in sorted(kwargs)},
    )


def _clone_output(output):
    """A copy of a recording's output, so no caller writes back into the buffer it replays."""
    if isinstance(output, torch.Tensor):
        return output.clone()
    return tuple(value.clone() for value in output)


def _cloned(gradient: torch.Tensor | None) -> torch.Tensor | None:
    """A copy of ``gradient``, or None where a recording wrote none."""
    return None if gradient is None else gradient.clone()


def _on_side_stream(function) -> None:
    """Run ``function`` ``_CAPTURE_WARMUPS`` times on a side stream and join it, as the CUDA graphs guide records: a
    recording may not hold a call's first runs."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(_CAPTURE_WARMUPS):
            function()
    torch.cuda.current_stream().wait_stream(stream)


class _LayerGraph:
    """One call of one decoder layer, recorded; ``grads`` also records the backward its recompute replays.

    The recording owns its memory pool: the backward reads the activations the forward's pool holds at the addresses it
    recorded, so no other graph is handed that memory.
    """

    def __init__(self, layer, upstream, args: tuple, kwargs: dict, *, grads: bool):
        self.layer = layer
        self.upstream = upstream
        self.grads = grads
        live = _live_tensors(args, kwargs)
        self.static_inputs = [_static_copy(tensor, grads and tensor.requires_grad) for tensor in live]
        self.static_args, self.static_kwargs = _static_call(args, kwargs, self.static_inputs)
        self.parameters = [parameter for parameter in layer.parameters() if parameter.requires_grad] if grads else []
        self.gradient_inputs = [tensor for tensor in self.static_inputs if tensor.requires_grad]
        # Per input, where its gradient sits among the ones the recorded backward writes, or None for a constant.
        slots = {id(tensor): index for index, tensor in enumerate(self.gradient_inputs)}
        self.gradient_slots = [slots.get(id(tensor)) for tensor in self.static_inputs]
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph: torch.cuda.CUDAGraph | None = None
        self.static_output = None
        self.gradient_buffers: list[torch.Tensor] = []
        self.captured_gradients: tuple[torch.Tensor | None, ...] = ()

    def capture(self) -> None:
        """Record this call: its forward, then the backward a gradient checkpoint's recompute replays after it."""
        _on_side_stream(self._call)
        with torch.cuda.graph(self.forward_graph):
            self.static_output = self._call()
        if not self.grads:
            return
        self.gradient_buffers = [torch.empty_like(output) for output in self._outputs()]
        _on_side_stream(self._differentiate)
        self.backward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.backward_graph):
            self.captured_gradients = self._differentiate()

    def _call(self):
        return self.upstream(self.layer, *self.static_args, **self.static_kwargs)

    def _outputs(self) -> tuple[torch.Tensor, ...]:
        output = self.static_output
        return (output,) if isinstance(output, torch.Tensor) else tuple(output)

    def _differentiate(self) -> tuple[torch.Tensor | None, ...]:
        """The gradient of every input that carries one, then of every trainable parameter."""
        return torch.autograd.grad(
            self._outputs(),
            [*self.gradient_inputs, *self.parameters],
            grad_outputs=self.gradient_buffers,
            retain_graph=True,
            allow_unused=True,
        )

    def replay(self, tensors: list[torch.Tensor]):
        """Load ``tensors`` into the recording and replay its forward."""
        with torch.no_grad():
            for static, tensor in zip(self.static_inputs, tensors, strict=True):
                if _is_broadcast(static):
                    _broadcast_source(static).copy_(_broadcast_source(tensor))
                else:
                    static.copy_(tensor)
        self.forward_graph.replay()
        return _clone_output(self.static_output)

    def replay_backward(self, grad_outputs: tuple[torch.Tensor | None, ...]) -> tuple[torch.Tensor | None, ...]:
        """Load the incoming gradient, replay the recorded backward, and return each input's and parameter's gradient
        in the order :class:`_GraphedLayerCall` hands them back."""
        with torch.no_grad():
            for buffer, gradient in zip(self.gradient_buffers, grad_outputs, strict=True):
                if gradient is None:
                    buffer.zero_()
                else:
                    buffer.copy_(gradient)
        self.backward_graph.replay()
        gradients = self.captured_gradients
        inputs = tuple(None if slot is None else _cloned(gradients[slot]) for slot in self.gradient_slots)
        return (*inputs, *(_cloned(gradient) for gradient in gradients[len(self.gradient_inputs) :]))


class _GraphedLayerCall(torch.autograd.Function):
    """Replays one recording of a decoder-layer call, forward and backward. The layer's trainable parameters ride in as
    extra inputs so autograd accumulates their gradients, as ``torch.cuda.make_graphed_callables`` arranges."""

    @staticmethod
    def forward(ctx, graph: _LayerGraph, *inputs: torch.Tensor):
        ctx.graph = graph
        # The layer's parameters follow the call's own tensors.
        return graph.replay(list(inputs[: len(graph.static_inputs)]))

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        return (None, *ctx.graph.replay_backward(grad_outputs))


def _has_plain_parameters(layer) -> bool:
    """A recording reads every tensor it touched at the address it held; a wrapper that swaps a parameter for an
    unsharded buffer each step (FSDP2's DTensor) would replay a stale one, so only ``nn.Parameter`` weights are
    recorded."""
    return all(isinstance(parameter, nn.Parameter) for parameter in layer.parameters())


def _restarts(position_ids: torch.Tensor) -> bool:
    """:func:`positions_restart`, read off the device once per ``position_ids`` tensor: every layer call of a forward
    shares it, and each read is a host sync."""
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _trains_adapters_only(layer) -> bool:
    """Whether every trainable parameter of ``layer`` is a LoRA adapter's, the frozen-base run the recordings are
    verified on, read once per layer."""
    adapters_only = layer.__dict__.get(_ADAPTERS_ONLY_ATTR)
    if adapters_only is None:
        adapters_only = all(
            ".lora_" in name for name, parameter in layer.named_parameters() if parameter.requires_grad
        )
        layer.__dict__[_ADAPTERS_ONLY_ATTR] = adapters_only
    return adapters_only


def _supports_layer_graph(layer, args: tuple, kwargs: dict, grads: bool) -> bool:
    """Whether this call is one a recording serves: a training call under the checkpoint, at a shape and on a layout
    the run keeps, with nothing the recording would bake a value of."""
    if not env_flag(_GRAPHS_FLAG, True):
        return False
    if torch.compiler.is_compiling() or not (layer.training and layer.gradient_checkpointing):
        return False
    if kwargs.get("cache") is not None or not args or not isinstance(args[0], torch.Tensor):
        return False
    if not all(
        value is None or isinstance(value, _SCALARS) or (isinstance(value, torch.Tensor) and value.is_cuda)
        for value in (*args, *kwargs.values())
    ):
        return False
    hidden_states = args[0]
    if hidden_states.dim() < 2:
        return False
    if hidden_states.shape[0] * hidden_states.shape[1] > env_int(_MAX_TOKENS_FLAG, _DEFAULT_MAX_TOKENS):
        return False
    # The short convolutions' taps at a document boundary are indices a recording would bake, and their own cache of
    # them would outlive the row, so a row whose positions restart runs eagerly.
    position_ids = kwargs.get("position_ids")
    if position_ids is not None and _restarts(position_ids):
        return False
    # A dropout draws a fresh mask from the global generator on every call, which a replay cannot do.
    if getattr(layer.self_attn, "attention_dropout", 0.0):
        return False
    if (
        grads
        and not any(tensor.requires_grad for tensor in _live_tensors(args, kwargs))
        and not any(parameter.requires_grad for parameter in layer.parameters())
    ):
        return False
    return _trains_adapters_only(layer) and _has_plain_parameters(layer)


def _graph_signature(args: tuple, kwargs: dict) -> tuple:
    """Every leaf in :func:`_live_tensors` order: a tensor's position or name, shape, stride, dtype and gradient need,
    or a scalar's value."""
    signature = []
    for key, value in (*enumerate(args), *sorted(kwargs.items())):
        if isinstance(value, torch.Tensor):
            signature.append((key, tuple(value.shape), tuple(value.stride()), value.dtype, value.requires_grad))
        else:
            signature.append((key, value))
    return tuple(signature)


def _capture_graph(layer, upstream, args: tuple, kwargs: dict, key: tuple, grads: bool) -> _LayerGraph | None:
    """Record the call, unless the process holds its budget of recordings already; None then runs the call eagerly."""
    global _budget_logged, _recorded
    if _recorded >= _MAX_GRAPHS:
        if not _budget_logged:
            _budget_logged = True
            logger.warning(
                f"Halting decoder-layer graph capture at {_MAX_GRAPHS} recordings; further layer calls run eagerly. "
                f"Set HALO_INKLING2_LAYER_GRAPHS=0 to run every call eagerly, or check which shapes the run reaches."
            )
        return None
    graph = _LayerGraph(layer, upstream, args, kwargs, grads=grads)
    graph.capture()
    layer.__dict__.setdefault(_GRAPHS_ATTR, {})[key] = graph
    _recorded += 1
    return graph


def graphed_decoder_layer(layer, upstream, args: tuple, kwargs: dict):
    """The layer call ``upstream(layer, *args, **kwargs)``, replayed from its recording when one serves it."""
    grads = torch.is_grad_enabled()
    if not _supports_layer_graph(layer, args, kwargs, grads):
        return upstream(layer, *args, **kwargs)
    key = (grads, _graph_signature(args, kwargs))
    graph = layer.__dict__.get(_GRAPHS_ATTR, {}).get(key)
    if graph is None:
        graph = _capture_graph(layer, upstream, args, kwargs, key, grads)
        if graph is None:
            return upstream(layer, *args, **kwargs)
    tensors = _live_tensors(args, kwargs)
    if not graph.grads:
        return graph.replay(tensors)
    return _GraphedLayerCall.apply(graph, *tensors, *graph.parameters)


def layer_graph_count(layer) -> int:
    """How many recordings ``layer`` holds; zero means every call of it ran eagerly."""
    return len(layer.__dict__.get(_GRAPHS_ATTR, {}))


def captured_layer_graph_count() -> int:
    """How many decoder-layer recordings this process has made; zero means every call ran eagerly."""
    return _recorded
