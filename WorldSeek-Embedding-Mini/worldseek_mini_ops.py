"""[serving patch 2026-12-01: M (rows) and T (token count) are runtime ints instead of tl.constexpr, so vLLM continuous batching does not trigger a Triton recompile for every new batch token count; masks only, numerics unchanged.]
Packed-u4 GPU operations with a per-tensor group size; unpack/dequantize tiles, never the full matrix.
Weights enter tl.dot as ((code - zero) * scale) computed in FP32 and rounded once to the activation dtype."""
import torch
import triton
import triton.language as tl


@triton.jit
def _linear(X, Q, S, Z, Y, M, N: tl.constexpr, K: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    offsets = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, tl.cdiv(K, BK)):
        kk = start * BK + offsets
        a = tl.load(X + rows[:, None] * K + kk[None, :], mask=(rows[:, None] < M) & (kk[None, :] < K), other=0)
        packed = tl.load(Q + cols[:, None] * (K // 2) + kk[None, :] // 2, mask=(cols[:, None] < N) & (kk[None, :] < K), other=0)
        codes = ((packed >> ((kk[None, :] % 2) * 4)) & 15).to(tl.float32)
        group = start * BK // G
        scale = tl.load(S + cols * (K // G) + group, mask=cols < N, other=0).to(tl.float32)
        zero = tl.load(Z + cols * (K // G) + group, mask=cols < N, other=0).to(tl.float32)
        weight = ((codes - zero[:, None]) * scale[:, None]).to(a.dtype)
        acc += tl.dot(a, tl.trans(weight))
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask=(rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _gather(IDS, Q, S, Z, LUT, SPECIAL, Y, T, D: tl.constexpr, V: tl.constexpr, SCALE: tl.constexpr,
            B: tl.constexpr, G: tl.constexpr):
    offsets = tl.program_id(0) * B + tl.arange(0, B)
    total = T * D
    rows = offsets // D
    columns = offsets % D
    index = tl.load(IDS + rows, mask=offsets < total, other=0)
    packed = tl.load(Q + index * (D // 2) + columns // 2, mask=offsets < total, other=0)
    code = ((packed >> ((columns % 2) * 4)) & 15).to(tl.float32)
    scale = tl.load(S + index * (D // G) + columns // G, mask=offsets < total, other=0).to(tl.float32)
    zero = tl.load(Z + index * (D // G) + columns // G, mask=offsets < total, other=0).to(tl.float32)
    value = (code - zero) * scale
    special = tl.load(LUT + index, mask=offsets < total, other=-1)
    override = tl.load(SPECIAL + tl.maximum(special, 0) * D + columns, mask=(offsets < total) & (special >= 0), other=0).to(tl.float32)
    value = tl.where(special >= 0, override, value) * SCALE
    tl.store(Y + offsets, value, mask=offsets < total)


BK = 64


def linear(x, packed, scales, zeros, n, group):
    x = x.contiguous()
    k = x.shape[-1]
    assert k % group == 0 and group % BK == 0 and scales.shape[1] * group == k, (k, group, tuple(scales.shape))
    m = x.numel() // k
    output = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
    _linear[(triton.cdiv(m, 16), triton.cdiv(n, 64))](x, packed, scales, zeros, output, m, n, k, 16, 64, BK, group, num_warps=4)
    return output


def gather(ids, packed, scales, zeros, lookup, special, dimension, group, scale=1.):
    assert dimension % group == 0 and scales.shape[1] * group == dimension
    ids = ids.contiguous()
    out = torch.empty((*ids.shape, dimension), device=ids.device, dtype=special.dtype)
    _gather[(triton.cdiv(ids.numel() * dimension, 256),)](ids, packed, scales, zeros, lookup, special, out, ids.numel(), dimension,
                                                          packed.shape[0], scale, 256, group)
    return out
