# -*- coding: utf-8 -*-
"""Shared helpers for the STDDN scheme-1 / scheme-2 screening experiments.

This module contains **no trainable parameters** and never touches the
microscopic (trajectory) network.  It provides only:

  * finite / validity masks and NaN-safe replacement;
  * an explicit physics residual loss whose weights and valid grids are taken
    from the ground-truth density ``D(P_gt)`` (shared by every experiment);
  * coherent-group construction over *observed* window-start states
    (Scheme 2, no future ground truth, no trainable parameters);
  * gradient routing that splits the group-mean ("common correction") from
    the within-group deviation (Scheme 2);
  * a small content-hashed cache for the Scheme-1 truth reference.

Everything here is deliberately pure/functional so that the same operators can
be reused by the baseline and by both candidate schemes.
"""

from __future__ import annotations

import hashlib

import torch

# Bump when the shared operator implementation changes; it participates in the
# truth-reference cache key so stale references are invalidated.
CODE_VERSION = "screen-v1"


# ---------------------------------------------------------------------------
# masks / NaN-safe handling
# ---------------------------------------------------------------------------
def finite_mask(coords: torch.Tensor) -> torch.Tensor:
    """``coords``: ``[..., 2]`` -> ``[...]`` bool, True where both parts finite.

    Coordinates are considered valid only when *both* components are finite
    (``NaN`` position marks a pedestrian that is not in the frame).  A genuine
    ``(0, 0)`` coordinate is finite and therefore kept.
    """
    return torch.isfinite(coords).all(dim=-1)


def safe_replace(coords: torch.Tensor, mask: torch.Tensor, value: float = 0.0) -> torch.Tensor:
    """Return ``coords`` with invalid entries (``mask == False``) replaced by a
    computation-safe ``value`` while keeping the autograd graph.

    ``coords``: ``[..., D]``, ``mask``: ``[...]`` bool.  The caller is
    responsible for applying the existence mask explicitly when aggregating
    (never rely on ``NaN * 0``).
    """
    m = mask.unsqueeze(-1)
    return torch.where(m, coords, torch.full_like(coords, float(value)))


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the entries where ``mask`` is True.

    Returns a (differentiable) zero when the mask is empty -- ``F.mse_loss`` of
    an empty selection is NaN and would poison the whole update.  ``NaN`` inputs
    are neutralised first so that the empty branch cannot produce ``NaN * 0``.
    """
    m = mask.bool()
    if int(m.sum()) == 0:
        return torch.nan_to_num(pred, nan=0.0).sum() * 0.0
    mm = m.unsqueeze(-1)
    return torch.nn.functional.mse_loss(
        torch.where(mm, pred, torch.zeros_like(pred))[m],
        torch.where(mm, target, torch.zeros_like(target))[m])


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim=None):
    """Mean of ``x`` over ``mask == 1`` entries (NaN-free, safe divisor)."""
    good = mask.to(x.dtype)
    if dim is None:
        den = good.sum()
        return (torch.where(mask, x, torch.zeros_like(x))).sum() / den.clamp(min=1.0)
    num = (torch.where(mask, x, torch.zeros_like(x))).sum(dim=dim)
    den = good.sum(dim=dim).clamp(min=1.0)
    return num / den


# ---------------------------------------------------------------------------
# physics loss (weights / validity defined by the ground-truth density only)
# ---------------------------------------------------------------------------
def physics_residual_loss(residual: torch.Tensor, label: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """``sum(w * m * residual^2) / (sum(m) + eps)`` with ``w = 1 + 20 * label``.

    ``residual``, ``label``: ``[..., H, W]``; ``valid_mask``: same shape, 1 on
    grids that are scored.  Both ``w`` and ``valid_mask`` are derived from the
    *same* ``label`` (= ``D(P_gt)``) for the baseline and for Scheme 1, so
    swapping the comparison target never swaps the weights.
    """
    weights = 1.0 + label * 20.0
    num = (weights * valid_mask * residual.pow(2)).sum()
    den = valid_mask.sum() + 1e-6
    return num / den


def density_valid_mask(label: torch.Tensor) -> torch.Tensor:
    """Scored grids for the physics loss: wherever the GT density is positive."""
    return (label > 0).to(label.dtype)


# ---------------------------------------------------------------------------
# Scheme 2: coherent groups + gradient routing
# ---------------------------------------------------------------------------
def build_coherent_groups(
    pos0: torch.Tensor,
    vel0: torch.Tensor,
    valid0: torch.Tensor,
    dist_threshold: float = 4.0,
    cos_threshold: float = 0.5,
    slow_threshold: float = 0.1,
):
    """Greedy, reproducible grouping over pedestrians using *observed*
    window-start states only (``pos0``/``vel0`` are detached, no future GT).

    ``pos0``, ``vel0``: ``[N, 2]``; ``valid0``: ``[N]`` bool.
    Returns ``list[list[int]]`` covering all ``N`` pedestrians (singletons for
    people that are slow, invalid, or do not satisfy the group conditions).

    A pedestrian joins a group only if it satisfies the distance *and*
    direction-cosine conditions with **every** current member, which prevents a
    connected component from chaining far-apart people.  Thresholds are fixed
    starting points (ETH: 4 m, cos >= 0.5, v < 0.1 m/s -> singleton).
    """
    n = pos0.shape[0]
    device = pos0.device
    if n == 0:
        return []

    speed = vel0.detach().norm(dim=-1)
    dirs = vel0.detach() / speed.clamp(min=1e-6).unsqueeze(-1)

    order = [i for i in range(n) if bool(valid0[i])]
    assigned = torch.zeros(n, dtype=torch.bool, device=device)
    groups = []

    for i in order:
        if bool(assigned[i]):
            continue
        group = [i]
        assigned[i] = True
        if float(speed[i]) < slow_threshold:
            groups.append(group)
            continue
        for j in order:
            if bool(assigned[j]) or j == i:
                continue
            if float(speed[j]) < slow_threshold:
                continue
            ok = True
            for k in group:
                if float((pos0[j] - pos0[k]).norm()) > dist_threshold:
                    ok = False
                    break
                if float(torch.dot(dirs[k], dirs[j])) < cos_threshold:
                    ok = False
                    break
            if ok:
                group.append(j)
                assigned[j] = True
        groups.append(group)

    for i in range(n):
        if not bool(assigned[i]):
            groups.append([i])

    return groups


def route_gradients(g: torch.Tensor, groups_per_b, valid: torch.Tensor, alpha: float) -> torch.Tensor:
    """Split each group's gradient into a common and a relative part.

    ``g``: ``[B, T, N, D]`` (gradient of the physics loss w.r.t. one state
    block, e.g. position *or* velocity -- never mixed).  ``groups_per_b``:
    ``list`` of length ``B`` holding ``build_coherent_groups`` output for each
    batch element.  ``valid``: ``[B, T, N]`` bool (members with a usable state
    at that time).  Returns a routed gradient of the same shape.

    ``g_coh_i = mean_G(g)``, ``g_rel_i = g_i - g_coh_i``,
    ``g_route_i = g_coh_i + alpha * g_rel_i`` (``alpha == 1`` -> identity).
    """
    out = g.clone()
    b_size = g.shape[0]
    for b in range(b_size):
        groups = groups_per_b[b] if groups_per_b is not None else None
        if not groups:
            continue
        for grp in groups:
            if len(grp) < 2:
                continue
            idx = torch.as_tensor(grp, dtype=torch.long, device=g.device)
            m_valid = valid[b, :, idx]                             # [T, m]
            cnt = m_valid.sum(dim=1, keepdim=True).clamp(min=1)    # [T, 1]
            g_sel = g[b, :, idx, :]                                # [T, m, D]
            g_masked = g_sel * m_valid.unsqueeze(-1).to(g_sel.dtype)
            coh = g_masked.sum(dim=1, keepdim=True) / cnt.unsqueeze(-1)  # [T, 1, D]
            rel = g_sel - coh
            routed = coh + alpha * rel
            # members without a usable state keep their original gradient
            routed = torch.where(m_valid.unsqueeze(-1), routed, g_sel)
            out[b, :, idx, :] = routed
    return out


def group_stats(groups_per_b):
    """Group-size / singleton statistics for logging (does not affect math)."""
    sizes = []
    single = 0
    for groups in groups_per_b:
        for grp in groups:
            sizes.append(len(grp))
            if len(grp) == 1:
                single += 1
    if not sizes:
        return {"num_groups": 0, "mean_size": 0.0, "max_size": 0, "singleton_ratio": 0.0, "num_peds": 0}
    n_groups = len(sizes)
    return {
        "num_groups": n_groups,
        "mean_size": float(sum(sizes)) / n_groups,
        "max_size": int(max(sizes)),
        "singleton_ratio": float(single) / n_groups,
        "num_peds": int(sum(sizes)),
    }


# ---------------------------------------------------------------------------
# Scheme 1: truth-reference cache
# ---------------------------------------------------------------------------
def tensor_hash(tensors) -> str:
    """Content hash over (shape, dtype, bytes) of a list of tensors."""
    h = hashlib.sha1()
    for t in tensors:
        if t is None:
            h.update(b"none")
            continue
        b = t.detach().to("cpu").contiguous()
        h.update(str(tuple(b.shape)).encode())
        h.update(str(b.dtype).encode())
        arr = b.numpy()
        if arr.dtype == bool:
            arr = arr.astype("uint8")
        h.update(arr.tobytes())
    return h.hexdigest()


class TruthReferenceCache:
    """Content-hashed cache for the Scheme-1 truth reference ``b_gt``.

    The key must include checkpoint hash, window id, mask, time axis, grid,
    temperature and the code version; anything that changes invalidates the
    entry.  The stored value is always detached.
    """

    def __init__(self, max_items: int = 8192):
        self._store = {}
        self.max_items = max_items

    def get(self, key):
        return self._store.get(key)

    def put(self, key, value):
        if len(self._store) >= self.max_items:
            self._store.clear()
        self._store[key] = value.detach()