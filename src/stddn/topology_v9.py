"""Closed-loop, batch-one topology cache. V10 reuses layer-wise message sums.
No changes to the backbone or the observation stream. CUDA capture is local to a call.
"""

import math
import torch
from models.depth import Decoder
from chart_v12 import MODES, LocalGraph
from models.st_model import (
    _new_pedestrian_flags,
    _observation_flags,
    _model_destination_acceleration as force,
)
from data.data import RawData


def nearest(p, ref, v, k, angle, radius, ids=None):
    if ids is None:
        r = ref[:, None] - p[:, :, None]
    else:
        r = (
            torch.gather(
                ref[:, None].expand(-1, p.shape[1], -1, -1),
                2,
                ids[..., None].expand(-1, -1, -1, 2),
            )
            - p[:, :, None]
        )
    r = r.masked_fill(r.isnan(), float("inf"))
    dist = r.norm(dim=-1)
    dr = v.nan_to_num()
    mag = dr.norm(dim=-1, keepdim=True)
    direction = dr / torch.where(mag == 0, 0.1, mag)
    cosine = torch.cosine_similarity(r, direction[:, :, None], dim=-1).nan_to_num(
        nan=-1.0
    )
    d, ix = dist.masked_fill(
        cosine < math.cos(3.14 * angle / 180.0), float("inf")
    ).sort(-1)
    ix = ix[..., :k]
    mask = (d[..., :k] <= radius).float()
    return (ix if ids is None else ids.gather(-1, ix)), mask


def rollout(model, data, start, mode, period, width=16, policy=None):
    if (
        torch.is_grad_enabled()
        or model.training
        or data.position.shape[0] != 1
        or period < 1
    ):
        raise ValueError("eval batch 1 only")
    if mode not in (
        "live",
        "frozen",
        "candidates",
        "features",
        "joint",
        "temporal",
        "messages",
        "oracleh",
        "direct",
        "response",
        "zero",
        "cold",
        *MODES,
    ):
        raise ValueError(mode)
    cfg = model.config
    net = model.pre_model
    p, v, a, dst, did, sf = [
        x[:, start].clone()
        for x in (
            data.position,
            data.velocity,
            data.acceleration,
            data.destination,
            data.dest_idx,
            data.self_features,
        )
    ]
    end = data.num_frames
    n = p.size(1)
    k = min(cfg.topk_ped, n)
    width = min(width, n)
    if width < k:
        raise ValueError("candidate set too small")
    desired = sf[..., -1:].clone()
    last = data.dest_num - 1
    obs = data.obstacles
    entry = _new_pedestrian_flags(data)
    observed = _observation_flags(data, cfg, entry).bool()
    time = p.new_zeros((1, n, 3))
    time[..., 2] = 1
    beta = p.new_zeros(1)
    decoder = Decoder(net, time, False)
    trace = p.new_zeros((1, end + 1, n, 10))
    trace[:, : start + 1, :, :6] = torch.cat(
        [x[:, : start + 1] for x in (data.position, data.velocity, data.acceleration)],
        -1,
    )
    history = data.self_hist_features[:, start].nan_to_num().contiguous()
    cursor = torch.tensor([start + 1], device=p.device)
    cached_idx = torch.empty((1, n, k), device=p.device, dtype=torch.long)
    cached_mask = p.new_empty(1, n, k)
    ids = cached_idx.new_empty(1, n, width)
    age = []
    obs_net = getattr(net, "has_obstacles", False)
    obs_idx = cached_idx.new_empty(1, n, min(cfg.topk_obs, obs.shape[-2]))
    obs_mask = torch.empty_like(obs_idx, dtype=p.dtype)

    transport = None
    if mode in ("joint", "temporal", "messages", "oracleh", "direct"):
        from message_v10 import Messages

        transport = Messages(net, n, p, mode, getattr(cfg, "proxy", None))

    if mode == "cold":
        from message_v10 import Messages

        transport = Messages(net, n, p, "joint", cfg.proxy)
    if mode in ("response", "zero"):
        from response_v11 import Response, Zero

        transport = (Response if mode == "response" else Zero)(
            net, n, p, mode, cfg.proxy
        )

    if mode in MODES:
        cls = getattr(cfg, "spatial_cls", LocalGraph)
        transport = cls(net, cfg, p, obs, mode)

    if policy is not None and mode != "retain":
        raise ValueError("the feedback protocol requires the calibrated chart")

    def encode(rebuild):
        if mode == "candidates":
            if rebuild:
                dist = (
                    (p[:, None] - p[:, :, None])
                    .square()
                    .sum(-1)
                    .nan_to_num(nan=float("inf"))
                )
                ids.copy_(dist.sort(-1).indices[..., :width])
            ix, mask = nearest(
                p, p, v, k, cfg.sight_angle_ped, cfg.dist_threshold_ped, ids
            )
        elif rebuild:
            ix, mask = nearest(p, p, v, k, cfg.sight_angle_ped, cfg.dist_threshold_ped)
            cached_idx.copy_(ix)
            cached_mask.copy_(mask)
        else:
            ix = cached_idx
            alive = torch.isfinite(p[..., 0])
            live = alive.gather(1, ix.flatten(1)).view_as(ix)
            mask = cached_mask * live
        if obs_net and (rebuild or mode == "candidates"):
            oi, om = nearest(
                p, obs, v, cfg.topk_obs, cfg.sight_angle_obs, cfg.dist_threshold_obs
            )
            obs_idx.copy_(oi)
            obs_mask.copy_(om)
        state = torch.cat((p, v, a), -1)
        ctx = (state, mask, sf, ix, history, obs, obs_idx, obs_mask)
        rep = net.encode_cached_context(a, beta, ctx, time_emb=time, trim_terminal=True)
        decoder.refresh(rep[-1])
        if mode == "response":
            transport.anchor(rep, history, v, a)
        elif mode in MODES:
            transport.anchor(rep, history, p, v, a)
        elif transport:
            transport.anchor(rep, history)
            if mode == "cold":
                # Never subtract a calibration error measured for an empty slot.
                missing = ~torch.isfinite(p[..., :1])
                transport.h.masked_fill_(missing, 0.0)
                transport.base.masked_fill_(missing, 0.0)

    history_only = getattr(transport, "history_only", False)

    def step(rebuild):
        feedback = rebuild and policy is not None and policy.measure and len(age) > 1
        if feedback:
            # Query the old chart before encode replaces its anchor, at exactly the
            # same on-policy state as the new full evaluation. The goal cancels.
            decoder.refresh(transport.current(history, p, v, a))
            approx = decoder(a, 0.0)
        if history_only:
            decoder.refresh(transport.advance(history, p, v, a, rebuild))
        elif rebuild or (mode != "features" and not transport):
            encode(rebuild)
        elif mode in MODES:
            decoder.refresh(transport.current(history, p, v, a))
        elif transport:
            decoder.refresh(transport.current(history, v, a, time, decoder.static))
        read = cursor.clamp_max(end - 1)

        def at(x):
            return x.index_select(1, read).squeeze(1)

        entering = at(observed) & (cursor < end)
        new = entering.unsqueeze(-1)
        goal = force(sf, model.tau)
        acc = decoder(a, goal)
        if feedback:
            policy.observe(p, approx - (acc - goal))
        vel = v + a * data.time_unit
        pos = p + v * data.time_unit
        idx = did + (torch.norm(p - dst, dim=-1) < 0.5).to(did.dtype)
        gone = idx > last
        pos.masked_fill_(gone.unsqueeze(-1), float("nan"))
        idx -= gone.to(idx.dtype)
        dest = torch.gather(
            data.waypoints, 1, idx[:, None, :, None].expand(-1, 1, -1, 2)
        ).squeeze(1)
        p.copy_(torch.where(new, at(data.position), pos))
        v.copy_(torch.where(new, at(data.velocity), vel))
        a.copy_(torch.where(new, at(data.acceleration), acc))
        dst.copy_(torch.where(new, at(data.destination), dest))
        did.copy_(torch.where(entering, at(data.dest_idx), idx))
        prev_v = torch.where(new, at(data.self_features[..., 2:4]), v)
        rel = dst - p
        rel.masked_fill_(rel.isnan(), 0.0)
        sf.copy_(torch.cat((rel, prev_v, a, desired), -1))
        history.copy_(
            torch.cat(
                (history[:, :, 1:], torch.cat((p, v, a), -1).nan_to_num().unsqueeze(2)),
                2,
            )
        )
        trace.index_copy_(
            1, cursor, torch.cat((p, v, a, goal, acc - goal), -1).unsqueeze(1)
        )
        cursor.add_(1)

    graphs = {}
    counts = {True: 0, False: 0}
    try:
        for t in range(start, end):
            fire = t == start or t % period == 0 or mode == "live"
            if policy is not None:
                fire = policy.due(t, start)
            if fire:
                age.append(t)
            if counts[fire] < 2:
                step(fire)
            else:
                if fire not in graphs:
                    graphs[fire] = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        graphs[fire], stream=torch.cuda.current_stream()
                    ):
                        step(fire)
                graphs[fire].replay()
            counts[fire] += 1
            if fire and policy is not None:
                policy.commit(t, data.time_unit)
    finally:
        if transport:
            transport.close()
    pos, vel, acc, fg, fi = [x.contiguous() for x in trace[:, :-1].split(2, dim=-1)]
    mask = ~pos[..., 0].isnan()
    mask[:, : start + 1] |= data.mask_p[:, : start + 1].bool()
    mask[:, :start] = data.mask_p[:, :start].bool()
    dst0 = data.destination.squeeze(0)
    calls = len(age) if mode == "features" or transport else end - start
    extra = max(calls - 1, 0) if policy is not None and policy.measure else 0
    model.last_refresh_stats = dict(
        model_calls=calls,
        history_calls=end - start if mode == "oracleh" else calls,
        proxy_calls=extra
        + (
            end - start
            if mode in ("joint", "temporal", "response", "zero", "cold", *MODES)
            else end - start - calls
            if mode == "direct"
            else 0
        ),
        receiver_calls=end - start
        if mode in ("joint", "messages", "oracleh", "direct", "zero", "cold")
        else calls,
        edge_calls=calls,
        neighbor_updates=age,
        moment_calls=(extra + end - start - (calls if mode == "plain" else 0))
        if mode in MODES
        else 0,
    )
    if history_only:
        model.last_refresh_stats.update(
            model_calls=0,
            edge_calls=0,
            receiver_calls=0,
            neighbor_updates=[],
            history_frames=age if not transport.direct else list(range(start, end)),
            history_calls=end - start if transport.direct else calls,
            proxy_calls=0 if transport.direct else end - start,
            moment_calls=end - start,
        )
    return (
        RawData(
            pos[0],
            vel[0],
            acc[0],
            dst0,
            dst0,
            data.obstacles[0],
            mask[0].float(),
            meta_data=data.meta_data,
        ),
        fg,
        fi,
    )
