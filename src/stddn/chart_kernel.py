"""Small batch-one, CUDA-only real-time moment update. No host decisions inside a replay."""

import torch
import triton
import triton.language as tl


@triton.jit
def _moments(
    P,
    V,
    A,
    R,
    S,
    IDs,
    N,
    M,
    B: tl.constexpr,
    K: tl.constexpr,
    C: tl.constexpr,
    R2: tl.constexpr,
    OBS: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.arange(0, B)
    px = tl.load(P + i * 2)
    py = tl.load(P + i * 2 + 1)
    vx = tl.load(V + i * 2)
    vy = tl.load(V + i * 2 + 1)
    ax = tl.load(A + i * 2)
    ay = tl.load(A + i * 2 + 1)
    rx = tl.load(R + j * 2, j < M, 0.0) - px
    ry = tl.load(R + j * 2 + 1, j < M, 0.0) - py
    speed = tl.sqrt(vx * vx + vy * vy)
    accel = tl.sqrt(ax * ax + ay * ay)
    d2 = rx * rx + ry * ry
    d = tl.sqrt(d2)
    denom = tl.where(speed == 0.0, 0.1, speed)
    ux = vx / denom
    uy = vy / denom
    cosine = (rx / tl.maximum(d, 1.0e-8)) * ux + (ry / tl.maximum(d, 1.0e-8)) * uy
    ok = (j < M) & (d2 <= R2) & (cosine >= C)
    deg = tl.minimum(tl.sum(ok.to(tl.int32), axis=0), K)
    left = tl.where(ok, d2, float("inf"))
    use = tl.full((B,), False, tl.int1)
    # Select the nearest K, retaining one index per distance tie.
    for q in tl.static_range(K):
        chosen = tl.argmin(left, axis=0, tie_break_left=True)
        hit = (j == chosen) & ok & (q < deg)
        use = use | hit
        left = tl.where(j == chosen, float("inf"), left)
        if not OBS:
            tl.store(IDs + i * K + q, tl.where(q < deg, chosen, -1))
    inv = 1.0 / tl.maximum(deg, 1)
    dist = tl.sum(tl.where(use, d, 0.0), axis=0) * inv
    tl.store(S + 8 * i, deg)
    tl.store(S + 8 * i + 1, speed)
    tl.store(S + 8 * i + 2, accel)
    tl.store(S + 8 * i + 3, dist)
    if not OBS:
        x = tl.load(V + j * 2, j < N, 0.0)
        y = tl.load(V + j * 2 + 1, j < N, 0.0)
        u = tl.load(A + j * 2, j < N, 0.0)
        w = tl.load(A + j * 2 + 1, j < N, 0.0)
        xx = rx + x - vx
        yy = ry + y - vy
        tl.store(
            S + 8 * i + 4, tl.sum(tl.where(use, tl.sqrt(x * x + y * y), 0.0), 0) * inv
        )
        tl.store(
            S + 8 * i + 5, tl.sum(tl.where(use, tl.sqrt(u * u + w * w), 0.0), 0) * inv
        )
        tl.store(
            S + 8 * i + 6,
            tl.sum(tl.where(use, tl.sqrt(xx * xx + yy * yy), 0.0), 0) * inv,
        )


@triton.jit
def _read(
    S,
    IDs,
    T,
    RES,
    KEY,
    Y,
    K: tl.constexpr,
    D: tl.constexpr,
    OBS: tl.constexpr,
    ANCHOR: tl.constexpr,
    MODE: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.arange(0, D)
    key = tl.load(S + 8 * i).to(tl.int32)
    s = tl.load(S + 8 * i + 1)
    a = tl.load(S + 8 * i + 2)
    old = key
    if not ANCHOR and MODE != "plain":
        old = tl.load(KEY + i)
    idx = key
    if MODE == "locked" and not ANCHOR:
        idx = tl.maximum(old, 0)
    if MODE == "linear":
        idx = 2
    t = T + idx * (8 * D) + j
    out = tl.load(t) + tl.load(t + D) * s + tl.load(t + 2 * D) * a
    if MODE == "linear":
        # One affine chart around capped degree 2. Central secant for the degree.
        for f in tl.static_range(8):
            x = 1.0
            if f == 1 or f == 4:
                x = 1.2
            if f == 2 or f == 5:
                x = 0.4
            if f == 3 or f == 7:
                x = 2.0
            if f == 6:
                x = 2.2
            out += (
                (key - 2)
                * 0.5
                * x
                * (tl.load(t + (8 + f) * D) - tl.load(t + (f - 8) * D))
            )
    if (MODE == "count" or MODE == "locked") or MODE == "degree":
        out += tl.load(t + 3 * D) * 2.0
        if not OBS:
            out += (
                tl.load(t + 4 * D) * 1.2
                + tl.load(t + 5 * D) * 0.4
                + tl.load(t + 6 * D) * 2.2
                + tl.load(t + 7 * D) * 2.0
            )
    else:
        out += tl.load(t + 3 * D) * tl.load(S + 8 * i + 3)
        if not OBS:
            for f in tl.static_range(4, 7):
                out += tl.load(t + f * D) * tl.load(S + 8 * i + f)
            q = tl.arange(0, 8)
            js = tl.load(IDs + i * K + q, q < K, -1)
            ks = tl.load(S + 8 * js, js >= 0, 0.0)
            if MODE == "radial":
                out += tl.load(t + 7 * D) * 2.0
            else:
                out += tl.load(t + 7 * D) * (tl.sum(ks, 0) / tl.maximum(key, 1))
    if ANCHOR:
        y = tl.load(Y + i * D + j)
        diff = y - out
        tl.store(RES + i * D + j, tl.where(tl.abs(diff) < 1.0e20, diff, 0.0))
        tl.store(KEY + i, key)
    else:
        if MODE != "plain":
            correction = tl.load(RES + i * D + j)
            if MODE != "atlas" and MODE != "count":
                out += correction
            else:
                out += tl.where(old == key, correction, 0.0)
        tl.store(Y + i * D + j, out)


def chart(p, v, a, ref, params, obs, res, key, mode, exact):
    tab, k, cos, radius = params
    n, m = p.shape[1], ref.shape[1]
    assert all(
        t.is_contiguous() and t.dtype == torch.float32 and t.is_cuda
        for t in (p, v, a, ref, tab, res)
    )
    assert 3 <= k <= 8 and tab.shape[2] in (8, 16, 32) and cos > 0
    b = max(32, triton.next_power_of_2(max(m, 1)))
    summary = p.new_empty(n, 8)
    ids = torch.empty(n, k, device=p.device, dtype=torch.int32)
    _moments[(n,)](
        p,
        v,
        a,
        ref,
        summary,
        ids,
        n,
        m,
        b,
        k,
        cos,
        radius**2,
        obs,
        num_warps=1 if b <= 256 else 4,
    )
    out = exact if exact is not None else torch.empty_like(res)
    _read[(n,)](
        summary,
        ids,
        tab,
        res,
        key,
        out,
        k,
        tab.shape[2],
        obs,
        exact is not None,
        mode,
        num_warps=1,
    )
    return out
