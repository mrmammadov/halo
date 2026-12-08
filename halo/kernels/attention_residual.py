"""Triton kernels for Inkling 2's attention residual: learned queries attend over a position's finished blocks and its
partial one, each normalized by a weightless RMS norm, as one autograd function. One program serves one position and
reads its blocks twice each way, so the fp32 stack of normalized blocks the eager form builds never reaches memory;
no atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One program's columns, a power of two as ``tl.arange`` takes; small enough that a block-by-query-by-column product
# of up to 16 x 4 x 64 fp32 stays in registers.
_BLOCK = 64
# Positions whose fp32 block stack the query gradient holds at once.
_QUERY_GRAD_POSITIONS = 1024
# Integer arguments that change between calls of one model: specialized, a stride or a count of 1 or a multiple of 16
# would select a binary the load-time warm-up never compiled.
_RUNTIME_INTS = ["positions_per_row", "n_blocks", "n_queries", "s_bb", "s_bt", "s_bk", "s_pb", "s_pt"]


@triton.jit
def _load_stack(blocks_ptr, partial_ptr, block_base, partial_base, cols, in_col, n_blocks, KP: tl.constexpr):
    """The ``[KP, BLOCK]`` fp32 tile of a position's blocks, then its partial block, then zeros."""
    k = tl.arange(0, KP)
    mask = (k < n_blocks)[:, None] & in_col[None, :]
    blocks = tl.load(blocks_ptr + block_base[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    partial = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
    return tl.where((k == n_blocks)[:, None], partial[None, :], blocks)


@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _residual_fwd_kernel(
    blocks_ptr, partial_ptr, query_ptr, out_ptr, rstd_ptr, weight_ptr,
    positions_per_row, n_blocks, n_queries, hidden, s_bb, s_bt, s_bk, s_pb, s_pt, eps, scale,
    KP: tl.constexpr, QP: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    position = tl.program_id(0).to(tl.int64)
    row, t = position // positions_per_row, position % positions_per_row
    k, q = tl.arange(0, KP), tl.arange(0, QP)
    block_base = row * s_bb + t * s_bt + k * s_bk
    partial_base = row * s_pb + t * s_pt
    squares = tl.zeros((KP,), dtype=tl.float32)
    dots = tl.zeros((KP, QP), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_stack(blocks_ptr, partial_ptr, block_base, partial_base, cols, in_col, n_blocks, KP)
        queries = tl.load(
            query_ptr + q[:, None] * hidden + cols[None, :], mask=(q < n_queries)[:, None] & in_col[None, :], other=0.0
        )
        squares += tl.sum(x * x, axis=1)
        dots += tl.sum(x[:, None, :] * queries[None, :, :], axis=2)
    rstd = tl.rsqrt(squares / hidden + eps)
    logits = tl.where((k <= n_blocks)[:, None], dots * rstd[:, None] * scale, float("-inf"))
    exps = tl.exp(logits - tl.max(logits, axis=0)[None, :])
    weights = exps / tl.sum(exps, axis=0)[None, :]
    tl.store(rstd_ptr + position * KP + k, rstd)
    tl.store(weight_ptr + position * KP * QP + k[:, None] * QP + q[None, :], weights)
    coefficients = weights * rstd[:, None]
    out_base = position * n_queries * hidden + q[:, None] * hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_stack(blocks_ptr, partial_ptr, block_base, partial_base, cols, in_col, n_blocks, KP)
        out = tl.sum(coefficients[:, :, None] * x[:, None, :], axis=0)
        tl.store(out_ptr + out_base + cols[None, :], out, mask=(q < n_queries)[:, None] & in_col[None, :])


@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _residual_bwd_kernel(
    blocks_ptr, partial_ptr, query_ptr, grad_ptr, rstd_ptr, weight_ptr, dblocks_ptr, dpartial_ptr, dlogits_ptr,
    positions_per_row, n_blocks, n_queries, hidden, s_bb, s_bt, s_bk, s_pb, s_pt, scale,
    KP: tl.constexpr, QP: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # With n_k = r_k x_k, s_qk = scale q_q.n_k, w = softmax_k(s) and out_q = sum_k w_qk n_k: g_qk = dout_q.n_k,
    # ds_qk = w_qk (g_qk - sum_j w_qj g_qj), dn_k = sum_q (w_qk dout_q + scale ds_qk q_q), and the weightless norm's
    # dx_k = r_k (dn_k - n_k mean(dn_k n_k)), where dn_k.n_k = sum_q (w_qk g_qk + ds_qk s_qk) needs no third pass.
    position = tl.program_id(0).to(tl.int64)
    row, t = position // positions_per_row, position % positions_per_row
    k, q = tl.arange(0, KP), tl.arange(0, QP)
    in_q = q < n_queries
    block_base = row * s_bb + t * s_bt + k * s_bk
    partial_base = row * s_pb + t * s_pt
    grad_base = position * n_queries * hidden + q[:, None] * hidden
    rstd = tl.load(rstd_ptr + position * KP + k)
    weights = tl.load(weight_ptr + position * KP * QP + k[:, None] * QP + q[None, :])
    grad_dots = tl.zeros((KP, QP), dtype=tl.float32)
    dots = tl.zeros((KP, QP), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_stack(blocks_ptr, partial_ptr, block_base, partial_base, cols, in_col, n_blocks, KP)
        q_mask = in_q[:, None] & in_col[None, :]
        grad = tl.load(grad_ptr + grad_base + cols[None, :], mask=q_mask, other=0.0)
        queries = tl.load(query_ptr + q[:, None] * hidden + cols[None, :], mask=q_mask, other=0.0)
        grad_dots += tl.sum(x[:, None, :] * grad[None, :, :], axis=2)
        dots += tl.sum(x[:, None, :] * queries[None, :, :], axis=2)
    g = grad_dots * rstd[:, None]
    dlogits = weights * (g - tl.sum(weights * g, axis=0)[None, :])
    projection = (tl.sum(weights * g, axis=1) + tl.sum(dlogits * dots * rstd[:, None] * scale, axis=1)) / hidden
    tl.store(dlogits_ptr + position * KP * QP + k[:, None] * QP + q[None, :], dlogits)
    is_block = k < n_blocks
    dblock_base = position * n_blocks * hidden + k * hidden
    dpartial_base = position * hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_stack(blocks_ptr, partial_ptr, block_base, partial_base, cols, in_col, n_blocks, KP)
        q_mask = in_q[:, None] & in_col[None, :]
        grad = tl.load(grad_ptr + grad_base + cols[None, :], mask=q_mask, other=0.0)
        queries = tl.load(query_ptr + q[:, None] * hidden + cols[None, :], mask=q_mask, other=0.0)
        dnormed = tl.sum(weights[:, :, None] * grad[None, :, :], axis=1)
        dnormed += scale * tl.sum(dlogits[:, :, None] * queries[None, :, :], axis=1)
        normed = x * rstd[:, None]
        dx = rstd[:, None] * (dnormed - normed * projection[:, None])
        tl.store(
            dblocks_ptr + dblock_base[:, None] + cols[None, :],
            dx.to(dblocks_ptr.dtype.element_ty),
            mask=is_block[:, None] & in_col[None, :],
        )
        partial_dx = tl.sum(tl.where((k == n_blocks)[:, None], dx, 0.0), axis=0)
        tl.store(dpartial_ptr + dpartial_base + cols, partial_dx.to(dpartial_ptr.dtype.element_ty), mask=in_col)


def _slots(n: int) -> int:
    return triton.next_power_of_2(max(n, 1))


def _require_layout(blocks: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor) -> None:
    if blocks.dim() != 4 or partial.shape != (*blocks.shape[:2], blocks.shape[-1]):
        raise ValueError(
            f"block_states {tuple(blocks.shape)} and partial_block_states {tuple(partial.shape)} are not [batch, seq, "
            "blocks, hidden] and [batch, seq, hidden]"
        )
    if queries.dim() != 2 or queries.shape[-1] != blocks.shape[-1]:
        raise ValueError(f"queries {tuple(queries.shape)} are not [num_queries, {blocks.shape[-1]}]")


def _last_dim_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


class _AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, blocks: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float, block_slots: int
    ) -> torch.Tensor:
        _require_layout(blocks, partial, queries)
        blocks, partial = _last_dim_contiguous(blocks), _last_dim_contiguous(partial)
        ctx.query_dtype = queries.dtype
        queries = queries.float().contiguous()
        rows, positions, n_blocks, hidden = blocks.shape
        n_queries = queries.shape[0]
        kp, qp = _slots(block_slots), _slots(n_queries)
        if n_blocks + 1 > block_slots:
            raise ValueError(
                f"{n_blocks} finished blocks and the partial one exceed the kernel's {block_slots} block slots: pass "
                "block_slots of at least the blocks the model closes plus one"
            )
        out = torch.empty(rows, positions, n_queries, hidden, device=blocks.device, dtype=torch.float32)
        rstd = torch.empty(rows * positions, kp, device=blocks.device, dtype=torch.float32)
        weights = torch.empty(rows * positions, kp, qp, device=blocks.device, dtype=torch.float32)
        # With no finished block the kernels read none; the partial block stands in for the empty tensor's pointer.
        block_arg = blocks if n_blocks else partial
        _residual_fwd_kernel[(rows * positions,)](
            block_arg, partial, queries, out, rstd, weights,
            positions, n_blocks, n_queries, hidden, *blocks.stride()[:3], *partial.stride()[:2], eps, hidden**-0.5,
            KP=kp, QP=qp, BLOCK=_BLOCK,
        )  # fmt: skip
        ctx.save_for_backward(blocks, partial, queries, rstd, weights)
        ctx.dims = (kp, qp, hidden**-0.5)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        blocks, partial, queries, rstd, weights = ctx.saved_tensors
        kp, qp, scale = ctx.dims
        rows, positions, n_blocks, hidden = blocks.shape
        grad_out = grad_out.float().contiguous()
        dblocks = torch.empty(blocks.shape, device=blocks.device, dtype=blocks.dtype)
        dpartial = torch.empty(partial.shape, device=partial.device, dtype=partial.dtype)
        dlogits = torch.empty_like(weights)
        block_arg, dblock_arg = (blocks, dblocks) if n_blocks else (partial, dpartial)
        _residual_bwd_kernel[(rows * positions,)](
            block_arg, partial, queries, grad_out, rstd, weights, dblock_arg, dpartial, dlogits,
            positions, n_blocks, queries.shape[0], hidden, *blocks.stride()[:3], *partial.stride()[:2], scale,
            KP=kp, QP=qp, BLOCK=_BLOCK,
        )  # fmt: skip
        dqueries = None
        if ctx.needs_input_grad[2]:
            dqueries = _query_grad(blocks, partial, rstd, dlogits, queries.shape[0], scale).to(ctx.query_dtype)
        return dblocks, dpartial, dqueries, None, None


def _query_grad(blocks, partial, rstd, dlogits, n_queries: int, scale: float) -> torch.Tensor:
    """``scale * sum_positions sum_k dlogits_qk n_k``, rebuilding the normalized stack in fp32 a chunk of positions at a
    time; only a trained query pays for it."""
    n_blocks, hidden = blocks.shape[-2:]
    positions = partial.numel() // hidden
    blocks, partial = blocks.reshape(positions, n_blocks, hidden), partial.reshape(positions, 1, hidden)
    coefficients = dlogits[:, : n_blocks + 1, :n_queries] * rstd[:, : n_blocks + 1, None]
    dqueries = torch.zeros(n_queries, hidden, device=blocks.device, dtype=torch.float32)
    for start in range(0, partial.shape[0], _QUERY_GRAD_POSITIONS):
        stop = start + _QUERY_GRAD_POSITIONS
        stack = torch.cat([blocks[start:stop].float(), partial[start:stop].float()], dim=-2)
        dqueries += torch.einsum("pkq,pkh->qh", coefficients[start:stop], stack)
    return dqueries * scale


def attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float, block_slots: int
) -> torch.Tensor:
    """``softmax_blocks(norm(stack) @ queries.T / sqrt(hidden)).T @ norm(stack)`` as ``[batch, seq, num_queries,
    hidden]`` fp32, where ``stack`` is a position's finished ``block_states`` then ``partial_block_states``, ``norm`` the
    weightless RMS norm in fp32, and ``block_slots`` at least the finished blocks plus one, fixed per model so every call
    shares one binary. Raises on another layout or on more blocks than the slots hold."""
    return _AttentionResidual.apply(block_states, partial_block_states, queries, eps, block_slots)


def warm_attention_residual_kernels(
    device: torch.device,
    block_dtype: torch.dtype,
    partial_dtype: torch.dtype,
    hidden: int,
    n_queries: int,
    block_slots: int,
) -> None:
    """Compile the residual's forward and backward for one block and partial dtype, width, query count and slot count.
    Rank-local."""
    options = {"device": device, "requires_grad": True}
    blocks = torch.zeros(1, 1, 1, hidden, dtype=block_dtype, **options)
    partial = torch.zeros(1, 1, hidden, dtype=partial_dtype, **options)
    queries = torch.zeros(n_queries, hidden, dtype=torch.float32, **options)
    out = attention_residual(blocks, partial, queries, 1e-6, block_slots)
    torch.autograd.grad(out, (blocks, partial, queries), torch.ones_like(out))
