"""Recompute the cheap neighborhood geometry. No intermediate edge embeddings."""

import torch
import triton
import triton.language as tl
from chart_kernel import _moments


@triton.jit
def _lift(P, V, S, IDs, U, K: tl.constexpr):
    i = tl.program_id(0)
    q = tl.arange(0, 8)
    j = tl.load(IDs + i * K + q, q < K, -1)
    ok = j >= 0
    n = tl.load(S + 8 * i)
    inv = 1.0 / tl.maximum(1.0, n)
    dx = tl.load(P + 2 * j, ok, 0.0) - tl.load(P + 2 * i)
    dy = tl.load(P + 2 * j + 1, ok, 0.0) - tl.load(P + 2 * i + 1)
    dvx = tl.load(V + 2 * j, ok, 0.0) - tl.load(V + 2 * i)
    dvy = tl.load(V + 2 * j + 1, ok, 0.0) - tl.load(V + 2 * i + 1)
    dl = tl.sqrt((dx + dvx) * (dx + dvx) + (dy + dvy) * (dy + dvy))
    k = tl.load(S + j * 8, ok, 0.0)
    km = tl.sum(k, 0) * inv
    tl.store(S + 8 * i + 7, km)
    r = tl.where(ok, tl.sqrt(dx * dx + dy * dy) - tl.load(S + 8 * i + 3), 0.0)
    s = tl.where(ok, tl.load(S + 8 * j + 1, ok, 0.0) - tl.load(S + 8 * i + 4), 0.0)
    a = tl.where(ok, tl.load(S + 8 * j + 2, ok, 0.0) - tl.load(S + 8 * i + 5), 0.0)
    d = tl.where(ok, dl - tl.load(S + 8 * i + 6), 0.0)
    b = tl.where(ok, k - km, 0.0)
    base = U + 15 * i
    tl.store(base + 0, tl.sum(r * r, 0) * inv)
    tl.store(base + 1, tl.sum(r * s, 0) * inv)
    tl.store(base + 2, tl.sum(r * a, 0) * inv)
    tl.store(base + 3, tl.sum(r * d, 0) * inv)
    tl.store(base + 4, tl.sum(r * b, 0) * inv)
    tl.store(base + 5, tl.sum(s * s, 0) * inv)
    tl.store(base + 6, tl.sum(s * a, 0) * inv)
    tl.store(base + 7, tl.sum(s * d, 0) * inv)
    tl.store(base + 8, tl.sum(s * b, 0) * inv)
    tl.store(base + 9, tl.sum(a * a, 0) * inv)
    tl.store(base + 10, tl.sum(a * d, 0) * inv)
    tl.store(base + 11, tl.sum(a * b, 0) * inv)
    tl.store(base + 12, tl.sum(d * d, 0) * inv)
    tl.store(base + 13, tl.sum(d * b, 0) * inv)
    tl.store(base + 14, tl.sum(b * b, 0) * inv)


@triton.jit
def _apply(
    S, U, T, C, RES, Y, D: tl.constexpr, ANCHOR: tl.constexpr, CORRECT: tl.constexpr
):
    i = tl.program_id(0)
    k = tl.load(S + i * 8).to(tl.int32)
    j = tl.arange(0, D)
    t = T + k * 51 * D + j
    val = tl.load(t)
    for f in tl.static_range(7):
        x = tl.load(S + 8 * i + 1 + f) - tl.load(C + f)
        val += x * tl.load(t + (f + 1) * D)
        for g in tl.static_range(f, 7):
            y = tl.load(S + 8 * i + 1 + g) - tl.load(C + g)
            val += x * y * tl.load(t + (8 + 7 * f - f * (f + 1) // 2 + g) * D)
    for q in tl.static_range(15):
        val += tl.load(U + 15 * i + q) * tl.load(t + (36 + q) * D)
    if ANCHOR:
        delta = tl.load(Y + i * D + j) - val
        tl.store(RES + i * D + j, tl.where(tl.abs(delta) < 1.0e20, delta, 0.0))
    else:
        if CORRECT:
            val += tl.load(RES + i * D + j)
        tl.store(Y + i * D + j, val)


def evaluate(p, v, a, params, tab, center, res, exact, correct=True):
    _, k, cos, radius = params
    n = p.shape[1]
    assert all(
        t.is_cuda and t.is_contiguous() and t.dtype == torch.float32
        for t in (p, v, a, tab, res, center)
    )
    assert (
        k <= 8
        and tab.shape[:2] == (k + 1, 51)
        and tab.shape[2] in (8, 16, 32)
        and cos > 0
    )
    b = max(32, triton.next_power_of_2(n))
    s = p.new_empty(n, 8)
    ids = torch.empty(n, k, device=p.device, dtype=torch.int32)
    u = p.new_empty(n, 15)
    _moments[(n,)](
        p,
        v,
        a,
        p,
        s,
        ids,
        n,
        n,
        b,
        k,
        cos,
        radius**2,
        False,
        num_warps=1 if b <= 256 else 4,
    )
    _lift[(n,)](p, v, s, ids, u, k, num_warps=1)
    out = exact if exact is not None else torch.empty_like(res)
    _apply[(n,)](
        s,
        u,
        tab,
        center,
        res,
        out,
        tab.shape[2],
        exact is not None,
        correct,
        num_warps=1,
    )
    return out
