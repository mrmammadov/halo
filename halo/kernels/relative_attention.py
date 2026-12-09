"""Triton kernels for Inkling 2's attention: causal grouped-query attention whose logits add a learned relative bias read
at each score's distance (none at or past the bias extent), whose keys run from a per-query first key (document start or
sliding-window edge) and skip padding, and whose output is scaled by a per-query sink's share, as one autograd function.
A query's bias at one distance comes from one key, so the backward writes the bias gradient in place, with no atomic."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Per kernel: its query tile, key tile, warps and pipeline stages, the fastest measured on H200. A 128-row forward tile
# needs 8 warps (at 4 it spills); the sliding dq kernel prefers narrower key tiles, the full one does not.
_FWD_TILES = (128, 128, 8, 2)
_DKV_TILES = (64, 64, 4, 2)
_DQ_TILES = (64, 64, 4, 2)
_DQ_SLIDING_TILES = (64, 32, 4, 2)
# The backward's logits are formed in log2 units so each exponential is one exp2, against a natural-log lse.
_LOG2E = tl.constexpr(1.4426950408889634)
# Integer arguments that change between calls of one model; specialized, a length or stride of 1 or a multiple of 16
# would select a binary the load-time warm-up never compiled.
_RUNTIME_INTS = [
    "length", "heads", "group", "extent",
    "sqb", "sqh", "sqt", "skb", "skh", "skt", "svb", "svh", "svt",
    "sbb", "sbh", "sbt", "sbe", "ssb", "ssh", "sst",
]  # fmt: skip


@triton.jit
def _scores(
    q, k, bias_ptr, first_ptr, valid_ptr, offs_m, offs_n, row, head, length, extent, scale,
    sbb, sbh, sbt, sbe,
):  # fmt: skip
    """The tile's scaled logits plus relative bias, the mask of reachable keys and the mask of in-extent distances."""
    distance = offs_m[:, None] - offs_n[None, :]
    first = tl.load(first_ptr + row * length + offs_m, mask=offs_m < length, other=0)
    valid_key = tl.load(valid_ptr + row * length + offs_n, mask=offs_n < length, other=0) > 0
    reach = (distance >= 0) & (offs_n[None, :] >= first[:, None]) & valid_key[None, :] & (offs_m[:, None] < length)
    in_extent = reach & (distance < extent)
    bias = tl.load(
        bias_ptr + row * sbb + head * sbh + offs_m[:, None] * sbt + distance * sbe, mask=in_extent, other=0.0
    ).to(tl.float32)
    return tl.dot(q, tl.trans(k)) * scale + bias, reach, in_extent, distance


@triton.jit
def _reach(offs_m, offs_n, distance, first_ptr, valid_key, row, length, masked):
    """The tile's reachable (query, key) pairs at the scores' shape. ``masked`` false means bounds and the key tile's
    valid flags proved every pair reachable, so the first-key load that could clear one is skipped."""
    reach = distance >= 0
    if masked:
        first = tl.load(first_ptr + row * length + offs_m, mask=offs_m < length, other=0)
        reach = reach & (offs_n[None, :] >= first[:, None]) & (offs_m[:, None] < length)
        reach = reach & (valid_key[None, :] > 0)
    return reach


@triton.jit
def _bias(bias_ptr, offs_m, distance, in_extent, row, head, sbb, sbh, sbt, sbe):
    """The tile's relative bias over the distances under the extent, in log2 units to match the scores."""
    bias = tl.load(
        bias_ptr + row * sbb + head * sbh + offs_m[:, None] * sbt + distance * sbe, mask=in_extent, other=0.0
    )
    return bias.to(tl.float32) * _LOG2E


@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _relative_attention_fwd_kernel(
    q_ptr, k_ptr, v_ptr, bias_ptr, sink_ptr, first_ptr, valid_ptr, out_ptr, lse_ptr,
    length, heads, group, extent,
    sqb, sqh, sqt, skb, skh, skt, svb, svh, svt, sbb, sbh, sbt, sbe, ssb, ssh, sst,
    scale,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):  # fmt: skip
    start_m = tl.program_id(0) * BLOCK_M
    row_head = tl.program_id(1)
    row, head = row_head // heads, row_head % heads
    kv_head = head // group
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    in_row = offs_m < length
    q = tl.load(
        q_ptr + row * sqb + head * sqh + offs_m[:, None] * sqt + offs_d[None, :], mask=in_row[:, None], other=0.0
    )
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # first_key is non-decreasing along a row, so the tile's first query bounds every key it reaches.
    lo = tl.load(first_ptr + row * length + start_m) // BLOCK_N * BLOCK_N
    hi = tl.minimum(start_m + BLOCK_M, length)
    for start_n in range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        in_keys = offs_n < length
        k = tl.load(
            k_ptr + row * skb + kv_head * skh + offs_n[:, None] * skt + offs_d[None, :],
            mask=in_keys[:, None],
            other=0.0,
        )
        v = tl.load(
            v_ptr + row * svb + kv_head * svh + offs_n[:, None] * svt + offs_d[None, :],
            mask=in_keys[:, None],
            other=0.0,
        )
        s, reach, _, _ = _scores(
            q, k, bias_ptr, first_ptr, valid_ptr, offs_m, offs_n, row, head, length, extent, scale, sbb, sbh, sbt, sbe
        )
        s = tl.where(reach, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    reached = l_i > 0
    lse = tl.where(reached, m_i + tl.log(tl.where(reached, l_i, 1.0)), float("-inf"))
    sink = tl.load(sink_ptr + row * ssb + head * ssh + offs_m * sst, mask=in_row, other=0.0).to(tl.float32)
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone.
    share = tl.where(reached, tl.sigmoid(lse - sink), 0.0)
    out = acc / tl.where(reached, l_i, 1.0)[:, None] * share[:, None]
    # [batch, seq, heads, head_dim], the layout the attention's output projection reads.
    out_offsets = ((row * length + offs_m) * heads + head)[:, None] * HEAD_DIM + offs_d[None, :]
    tl.store(out_ptr + out_offsets, out.to(out_ptr.dtype.element_ty), mask=in_row[:, None])
    tl.store(lse_ptr + row_head * length + offs_m, lse, mask=in_row)


@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _relative_attention_dkv_kernel(
    q_ptr, k_ptr, v_ptr, bias_ptr, first_ptr, valid_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr,
    length, heads, group, extent,
    sqb, sqh, sqt, skb, skh, skt, svb, svh, svt, sbb, sbh, sbt, sbe, ssb, ssh, sst,
    scale, window,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SLIDING: tl.constexpr,
):  # fmt: skip
    start_n = tl.program_id(0) * BLOCK_N
    row_kv = tl.program_id(1)
    kv_heads = heads // group
    row, kv_head = row_kv // kv_heads, row_kv % kv_heads
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    in_keys = offs_n < length
    k = tl.load(
        k_ptr + row * skb + kv_head * skh + offs_n[:, None] * skt + offs_d[None, :], mask=in_keys[:, None], other=0.0
    )
    v = tl.load(
        v_ptr + row * svb + kv_head * svh + offs_n[:, None] * svt + offs_d[None, :], mask=in_keys[:, None], other=0.0
    )
    valid_key = tl.load(valid_ptr + row * length + offs_n, mask=in_keys, other=0)
    dk = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
    log2_scale = scale * _LOG2E
    lo = start_n // BLOCK_M * BLOCK_M
    hi = tl.minimum(start_n + BLOCK_N + window - 1, length) if SLIDING else length
    for g in range(group):
        head = kv_head * group + g
        row_head = row * heads + head
        for start_m in range(lo, hi, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            in_row = offs_m < length
            q = tl.load(
                q_ptr + row * sqb + head * sqh + offs_m[:, None] * sqt + offs_d[None, :],
                mask=in_row[:, None],
                other=0.0,
            )
            # dout, scaled by the sink share, in the forward output's [batch, seq, heads, head_dim] layout.
            do_offsets = ((row * length + offs_m) * heads + head)[:, None] * HEAD_DIM + offs_d[None, :]
            do = tl.load(do_ptr + do_offsets, mask=in_row[:, None], other=0.0)
            lse = tl.load(lse_ptr + row_head * length + offs_m, mask=in_row, other=float("-inf"))
            delta = tl.load(delta_ptr + row_head * length + offs_m, mask=in_row, other=0.0)
            distance = offs_m[:, None] - offs_n[None, :]
            s = tl.dot(q, tl.trans(k)) * log2_scale
            reach = _reach(offs_m, offs_n, distance, first_ptr, valid_key, row, length, True)
            # A key tile whose nearest distance is at or past the extent takes no bias.
            if start_m - (start_n + BLOCK_N - 1) < extent:
                s += _bias(bias_ptr, offs_m, distance, reach & (distance < extent), row, head, sbb, sbh, sbt, sbe)
            live = reach & (lse[:, None] > float("-inf"))
            p = tl.where(live, tl.exp2(s - tl.where(live, lse[:, None] * _LOG2E, 0.0)), 0.0)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None])
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    out_offsets = (row_kv * length + offs_n)[:, None] * HEAD_DIM + offs_d[None, :]
    tl.store(dk_ptr + out_offsets, (dk * scale).to(dk_ptr.dtype.element_ty), mask=in_keys[:, None])
    tl.store(dv_ptr + out_offsets, dv.to(dv_ptr.dtype.element_ty), mask=in_keys[:, None])


@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _relative_attention_dq_kernel(
    q_ptr, k_ptr, v_ptr, bias_ptr, first_ptr, valid_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr, dbias_ptr,
    length, heads, group, extent,
    sqb, sqh, sqt, skb, skh, skt, svb, svh, svt, sbb, sbh, sbt, sbe, ssb, ssh, sst,
    scale,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):  # fmt: skip
    start_m = tl.program_id(0) * BLOCK_M
    row_head = tl.program_id(1)
    row, head = row_head // heads, row_head % heads
    kv_head = head // group
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    in_row = offs_m < length
    q = tl.load(
        q_ptr + row * sqb + head * sqh + offs_m[:, None] * sqt + offs_d[None, :], mask=in_row[:, None], other=0.0
    )
    do_offsets = ((row * length + offs_m) * heads + head)[:, None] * HEAD_DIM + offs_d[None, :]
    do = tl.load(do_ptr + do_offsets, mask=in_row[:, None], other=0.0)
    lse = tl.load(lse_ptr + row_head * length + offs_m, mask=in_row, other=float("-inf"))
    delta = tl.load(delta_ptr + row_head * length + offs_m, mask=in_row, other=0.0)
    dq = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    log2_scale = scale * _LOG2E
    lo = tl.load(first_ptr + row * length + start_m) // BLOCK_N * BLOCK_N
    hi = tl.minimum(start_m + BLOCK_M, length)
    # The tile's last query bounds every key the tile reaches, so no key before it needs the reach mask.
    last_first = tl.load(first_ptr + row * length + tl.minimum(start_m + BLOCK_M - 1, length - 1))
    for start_n in range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        in_keys = offs_n < length
        distance = offs_m[:, None] - offs_n[None, :]
        k = tl.load(
            k_ptr + row * skb + kv_head * skh + offs_n[:, None] * skt + offs_d[None, :],
            mask=in_keys[:, None],
            other=0.0,
        )
        v = tl.load(
            v_ptr + row * svb + kv_head * svh + offs_n[:, None] * svt + offs_d[None, :],
            mask=in_keys[:, None],
            other=0.0,
        )
        valid_key = tl.load(valid_ptr + row * length + offs_n, mask=in_keys, other=0)
        s = tl.dot(q, tl.trans(k)) * log2_scale
        # Bounds settle every pair of a tile unless it crosses the diagonal, a query's first key or the row's end, or the
        # tile holds a key that is padding.
        masked = (
            (start_n + BLOCK_N - 1 > start_m)
            | (start_n < last_first)
            | (start_m + BLOCK_M > length)
            | (start_n + BLOCK_N > length)
            | (tl.min(valid_key) == 0)
        )  # fmt: skip
        in_extent = start_m - (start_n + BLOCK_N - 1) < extent
        reach = distance >= 0
        if masked:
            reach = _reach(offs_m, offs_n, distance, first_ptr, valid_key, row, length, masked)
        extent_mask = reach & (distance < extent)
        # A key tile whose nearest distance is at or past the extent takes no bias and writes no bias gradient.
        if in_extent:
            s += _bias(bias_ptr, offs_m, distance, extent_mask, row, head, sbb, sbh, sbt, sbe)
        if masked:
            s = tl.where(reach, s, float("-inf"))
        live = lse[:, None] > float("-inf")
        p = tl.where(live, tl.exp2(s - tl.where(live, lse[:, None] * _LOG2E, 0.0)), 0.0)
        ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None])
        dq += tl.dot(ds.to(k.dtype), k)
        if in_extent:
            # The gradient lands in the bias's own layout, one key's per (query, distance), written once.
            tl.store(
                dbias_ptr + row * sbb + head * sbh + offs_m[:, None] * sbt + distance * sbe,
                ds.to(dbias_ptr.dtype.element_ty),
                mask=extent_mask,
            )
    tl.store(dq_ptr + (row_head * length + offs_m)[:, None] * HEAD_DIM + offs_d[None, :], (dq * scale).to(dq_ptr.dtype.element_ty), mask=in_row[:, None])  # fmt: skip


def _strides(t: torch.Tensor, n: int) -> tuple[int, ...]:
    return tuple(t.stride()[:n])


class _RelativeAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, bias, sinks, first_key, valid_key, scale, window):
        batch, heads, length, head_dim = query.shape
        group = heads // key.shape[1]
        query, key, value = (t if t.stride(-1) == 1 else t.contiguous() for t in (query, key, value))
        first_key, valid_key = first_key.to(torch.int32).contiguous(), valid_key.to(torch.int32).contiguous()
        out = torch.empty(batch, length, heads, head_dim, device=query.device, dtype=query.dtype)
        lse = torch.empty(batch, heads, length, device=query.device, dtype=torch.float32)
        extent = bias.shape[-1]
        strides = (
            *_strides(query, 3), *_strides(key, 3), *_strides(value, 3), *bias.stride(), *_strides(sinks, 3)
        )  # fmt: skip
        _relative_attention_fwd_kernel[(triton.cdiv(length, _FWD_TILES[0]), batch * heads)](
            query, key, value, bias, sinks, first_key, valid_key, out, lse,
            length, heads, group, extent, *strides, scale,
            HEAD_DIM=head_dim, BLOCK_M=_FWD_TILES[0], BLOCK_N=_FWD_TILES[1],
            num_warps=_FWD_TILES[2], num_stages=_FWD_TILES[3],
        )  # fmt: skip
        ctx.save_for_backward(query, key, value, bias, sinks, first_key, valid_key, out, lse)
        ctx.scale, ctx.window = scale, window
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        query, key, value, bias, sinks, first_key, valid_key, out, lse = ctx.saved_tensors
        batch, heads, length, head_dim = query.shape
        group = heads // key.shape[1]
        extent = bias.shape[-1]
        # out = share * attention, share = sigmoid(lse - sink): the attention backward runs on dout * share, its
        # softmax term on rowsum(that * out), and the sink takes -(1 - share) * rowsum(dout * out).
        share = torch.where(
            torch.isinf(lse), torch.zeros_like(lse), torch.sigmoid(lse - sinks.squeeze(-1).float())
        )  # [batch, heads, seq]
        dout_out = (grad_out.float() * out.float()).sum(-1).transpose(1, 2)  # [batch, heads, seq]
        scaled_dout = (grad_out.float() * share.transpose(1, 2).unsqueeze(-1)).to(query.dtype).contiguous()
        delta = (share * dout_out).contiguous()
        dsinks = (-(1 - share) * dout_out).unsqueeze(-1).to(sinks.dtype)
        # Contiguous [batch, heads, seq, head_dim], the layout the kernels write, whatever the inputs' strides.
        dq = torch.empty(query.shape, device=query.device, dtype=query.dtype)
        dk = torch.empty(key.shape, device=key.device, dtype=key.dtype)
        dv = torch.empty(value.shape, device=value.device, dtype=value.dtype)
        # In the bias's own layout: a contiguous dbias would cost autograd a copy of every layer's gradient.
        dbias = torch.zeros_like(bias)
        if dbias.stride() != bias.stride():
            raise RuntimeError(
                f"relative attention: dbias has strides {dbias.stride()} where bias has {bias.stride()}, because "
                "torch.zeros_like keeps a layout only when it is dense; the dq kernel writes dbias at bias.stride() "
                "offsets, so make the bias a dense tensor before the attention"
            )
        strides = (
            *_strides(query, 3), *_strides(key, 3), *_strides(value, 3), *bias.stride(), *_strides(sinks, 3)
        )  # fmt: skip
        sliding = ctx.window is not None
        _relative_attention_dkv_kernel[(triton.cdiv(length, _DKV_TILES[1]), batch * key.shape[1])](
            query, key, value, bias, first_key, valid_key, scaled_dout, lse, delta, dk, dv,
            length, heads, group, extent, *strides, ctx.scale, ctx.window if sliding else 0,
            HEAD_DIM=head_dim, BLOCK_M=_DKV_TILES[0], BLOCK_N=_DKV_TILES[1], SLIDING=sliding,
            num_warps=_DKV_TILES[2], num_stages=_DKV_TILES[3],
        )  # fmt: skip
        dq_tiles = _DQ_SLIDING_TILES if sliding else _DQ_TILES
        _relative_attention_dq_kernel[(triton.cdiv(length, dq_tiles[0]), batch * heads)](
            query, key, value, bias, first_key, valid_key, scaled_dout, lse, delta, dq, dbias,
            length, heads, group, extent, *strides, ctx.scale,
            HEAD_DIM=head_dim, BLOCK_M=dq_tiles[0], BLOCK_N=dq_tiles[1],
            num_warps=dq_tiles[2], num_stages=dq_tiles[3],
        )  # fmt: skip
        return dq, dk, dv, dbias, dsinks, None, None, None, None


def relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    sinks: torch.Tensor,
    first_key: torch.Tensor,
    valid_key: torch.Tensor,
    scale: float,
    window: int | None,
) -> torch.Tensor:
    """``[batch, seq, heads, head_dim]`` attention of ``query`` ``[batch, heads, seq, head_dim]`` over ``key`` and
    ``value`` ``[batch, kv_heads, seq, head_dim]``: logits ``scale * q.k`` plus ``bias[b, h, q, q - k]`` where that
    distance is under ``bias.shape[-1]``, keys from ``first_key[b, q]`` to ``q`` that ``valid_key[b, k]`` marks, and the
    result scaled by ``sigmoid(lse - sinks[b, h, q])``. ``first_key`` must not decrease along a row; ``window`` bounds how
    far past a key its queries reach (``None`` for full attention), matching ``first_key``'s window."""
    return _RelativeAttention.apply(query, key, value, bias, sinks, first_key, valid_key, scale, window)
