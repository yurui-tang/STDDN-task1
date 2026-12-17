import triton
import triton.language as tl


@triton.jit
def select(P, V, A, R, S, IDs, M, B: tl.constexpr, C: tl.constexpr, R2: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, B)
    rx = tl.load(R + 2 * j, j < M, 0.0) - tl.load(P + 2 * i)
    ry = tl.load(R + 2 * j + 1, j < M, 0.0) - tl.load(P + 2 * i + 1)
    vx = tl.load(V + 2 * i)
    vy = tl.load(V + 2 * i + 1)
    ax = tl.load(A + 2 * i)
    ay = tl.load(A + 2 * i + 1)
    s = tl.sqrt(vx * vx + vy * vy)
    d2 = rx * rx + ry * ry
    d = tl.maximum(tl.sqrt(d2), 1.0e-8)
    mag = tl.where(s == 0.0, 0.1, s)
    cs = (rx / d) * (vx / mag) + (ry / d) * (vy / mag)
    ok = (j < M) & (d2 <= R2) & (cs >= C)
    left = tl.where(ok, d2, float("inf"))
    k = tl.minimum(tl.sum(ok.to(tl.int32), 0), 5)
    for q in tl.static_range(5):
        ix = tl.argmin(left, 0, tie_break_left=True)
        tl.store(IDs + i * 5 + q, tl.where(q < k, ix, -1))
        left = tl.where(j == ix, float("inf"), left)
    tl.store(S + 8 * i, k)
    tl.store(S + 8 * i + 1, s)
    tl.store(S + 8 * i + 2, tl.sqrt(ax * ax + ay * ay))
