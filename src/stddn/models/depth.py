"""Refresh-boundary rollout for the batch-one, acceleration STDDN simulator.

No persistent scene cache. Setup, CUDA graph capture and final copies all belong
inside simulate. A graph covers a single causal step, never a refresh decision.
"""
import torch
import torch.nn.functional as F

from data.data import Pedestrians, RawData
from target_refresh import TargetRefreshController


class SingleFramePedestrians(Pedestrians):
    @staticmethod
    def get_heading_direction(velocity):
        if velocity.shape[-3] != 1:
            raise ValueError('Single-frame normalization cannot interpolate across frames')
        # Forward/backward filling cannot change a one-frame velocity.
        norm = torch.norm(velocity, p=2, dim=-1, keepdim=True)
        return velocity / torch.where(norm == 0, 0.1, norm)


class Decoder:
    def __init__(self, net, time_emb, split):
        self.net, self.time, self.split = net, time_emb, split
        self.static = None
        self.transport = None
        if split:
            linear = net.concat_ped1
            n = net.input_embedding_layer_spatial.out_features
            wc, wx, wt = linear.weight.split([linear.in_features-n-3, n, 3], dim=1)
            self.static_weight = torch.cat((wc, wt), dim=1)
            self.dynamic_weight = wx.contiguous()

    def refresh(self, ctx):
        if self.split:
            ctx = F.linear(torch.cat((ctx, self.time), dim=-1), self.static_weight,
                           self.net.concat_ped1.bias)
        # The captured graph always reads from the same address.
        if self.static is None:
            self.static = torch.empty_like(ctx)
        self.static.copy_(ctx)

    def __call__(self, acc, goal):
        net = self.net
        emb = net.relu(net.input_embedding_layer_spatial(acc))
        if self.split:
            hidden = F.linear(emb, self.dynamic_weight) + self.static
        else:
            context = self.static if self.transport is None else self.transport.apply(self.static)
            hidden = net.concat_ped1(torch.cat((context, emb, self.time), -1))
        return net.decode_ped1(net.relu2(hidden)) + goal


def history_context(net, cached, history):
    """Re-encode only the temporal branch. Preserve the backbone-specific order."""
    h = net.relu1(net.history_encoder(history))
    _, (last, _) = net.history_LSTM(h.flatten(0, 1))
    fresh = net.lstm_output(last.view(*h.shape[:2], -1))
    if len(cached) == 3:
        return torch.cat((cached[0], fresh), -1)
    if len(cached) == 4:
        return torch.cat([fresh, cached[1]] + ([] if cached[2] is None else [cached[2]]), -1)
    raise ValueError('Unsupported context layout')


class RefreshEncoder:
    """Replay the fixed-size neural encoder when a variable-size refresh is due."""
    def __init__(self, net, beta, time, cfg):
        self.net, self.beta, self.time = net, beta, time
        self.trim = cfg.trim_terminal
        self.capture = cfg.capture_encoder
        self.calls = 0
        self.graph = None

    def encode(self, ctx):
        return self.net.encode_cached_context(ctx[0][..., 4:6], self.beta, ctx,
                                              time_emb=self.time, trim_terminal=self.trim)

    def __call__(self, inputs):
        self.calls += 1
        if not self.capture or self.calls < 3:
            return self.encode(inputs)
        if self.graph is None:
            self.ctx = tuple(x.clone() for x in inputs)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.outputs = self.encode(self.ctx)
        else:
            for i in (0, 1, 3, 4, 6, 7):
                # self features (2) are consumed in the live decoder, obstacles (5) are fixed.
                self.ctx[i].copy_(inputs[i])
        self.graph.replay()
        return self.outputs


def simulate_depth(model, data, start):
    from models.st_model import (_model_destination_acceleration as force,
                                 _new_pedestrian_flags, _observation_flags, _refresh_target_geometry)
    cfg = model.config
    if (model.training or torch.is_grad_enabled() or cfg.esti_goal != 'acce' or
            cfg.refresh_policy != 'risk_budget_global_feature_sparse' or cfg.strict_coverage or
            cfg.num_history_velocity != 1 or data.position.size(0) != 1):
        raise ValueError('Depth rollout requires eval, no gradients, global non-strict risk, '
                         'one scene, acceleration and one velocity history slot')
    terminal = data.num_frames
    device = data.position.device
    if not 0 <= start < terminal or not torch.isfinite(data.position[:, start]).all(-1).any():
        raise ValueError('Expected a valid active start frame')
    controller = TargetRefreshController.from_config(cfg, device=device)
    ped = SingleFramePedestrians()
    entry = _new_pedestrian_flags(data).bool()
    observation = _observation_flags(data, cfg, entry).bool()
    remember_goal = getattr(cfg, 'remember_goal', False)
    clock = interaction = adaptive = None
    if getattr(cfg, 'clock_mode', None) == 'state':
        from state_clock_v7 import make_state_clock
        if cfg.branch_policy != 'joint' or not cfg.fixed_clock or cfg.history_stride:
            raise ValueError('State clock requires the joint execution path and no parallel clock')
        adaptive = make_state_clock(cfg.state_rule, entry, start, cfg.skip_frames - 1)
    elif getattr(cfg, 'clock_mode', None) == 'approach':
        from refresh_clock import InteractionClock
        interaction = InteractionClock(cfg, entry, start, terminal)
    elif getattr(cfg, 'clock_mode', None):
        from refresh_clock import make_clock
        clock = make_clock(cfg, entry, start, terminal)
    p, v, a, dst, did, sf = [x[:, start].clone() for x in
        (data.position, data.velocity, data.acceleration, data.destination, data.dest_idx, data.self_features)]
    desired = sf[..., -1:].clone()
    hist0 = data.self_hist_features[:, start]
    length = hist0.size(-2)
    beta = p.new_zeros(1)
    time = p.new_zeros((*p.shape[:-1], 3))
    time[..., 2] = 1
    decoder = Decoder(model.pre_model, time, cfg.split_decoder)
    correction = getattr(cfg, 'transport_mode', None)
    if correction:
        from transport_v8 import HistoryTransport
        if cfg.split_decoder or cfg.history_stride or cfg.branch_policy != 'joint' or getattr(cfg,'cache_center','off') != 'off':
            raise ValueError('Transport requires one unmodified joint cache')
        decoder.transport = HistoryTransport(model.pre_model, hist0, cfg.proxy, correction)
    encoder = RefreshEncoder(model.pre_model, beta, time, cfg)
    # Columns: next position, velocity, acceleration, diagnostic goal and interaction forces.
    trace = p.new_zeros((1, terminal + 1, p.size(1), 10))
    trace[:, :start+1, :, :6] = torch.cat([x[:, :start+1] for x in
                                         (data.position, data.velocity, data.acceleration)], -1)
    geom = [x[:, start].clone() for x in (data.ped_features, data.obs_features)]
    dest_features = dst - p
    dest_features.masked_fill_(dest_features.isnan(), 0.)
    geom += [dest_features] + [x[:, start].clone() for x in
            (data.near_ped_idx, data.neigh_ped_mask, data.near_obstacle_idx, data.neigh_obs_mask)]
    cursor = torch.tensor([start+1], device=device, dtype=torch.long)
    last_dest = data.dest_num - 1

    def step():
        # The observation mask is independent of the event trigger.
        read = cursor.clamp_max(terminal-1)
        def at(x):
            return x.index_select(1, read).squeeze(1)
        entering = at(observation) & (cursor < terminal)
        new = entering.unsqueeze(-1)
        goal = force(sf, model.tau)
        acc = decoder(a, goal)
        vel = v + a * data.time_unit
        pos = p + v * data.time_unit
        idx = did + (torch.norm(p - dst, dim=-1) < 0.5).to(did.dtype)
        exit_mask = idx > last_dest
        pos.masked_fill_(exit_mask.unsqueeze(-1), float('nan'))
        idx -= exit_mask.to(idx.dtype)
        dest = torch.gather(data.waypoints, 1, idx[:,None,:,None].expand(-1,1,-1,2)).squeeze(1)
        p.copy_(torch.where(new, at(data.position), pos))
        v.copy_(torch.where(new, at(data.velocity), vel))
        a.copy_(torch.where(new, at(data.acceleration), acc))
        dst.copy_(torch.where(new, at(data.destination), dest))
        did.copy_(torch.where(entering, at(data.dest_idx), idx))
        hist_v = torch.where(new, at(data.self_features[..., 2:4]), v)
        rel = dst - p
        rel.masked_fill_(rel.isnan(), 0.)
        sf.copy_(torch.cat((rel, hist_v, a, desired), -1))
        trace.index_copy_(1, cursor, torch.cat((p, v, a, goal, acc-goal), -1).unsqueeze(1))
        if correction:
            decoder.transport.append(p, v, a)
        cursor.add_(1)

    graph = None
    check_frames = []
    refresh_frames = []
    spatial_frames = []
    history_frames = []
    drift_scores = []
    expired_checks = 0
    encoded = None
    branch = getattr(cfg, 'branch_policy', 'joint')
    history_stride = getattr(cfg, 'history_stride', 0)
    if history_stride and (branch != 'joint' or clock is None):
        raise ValueError('Independent history updates require an explicit fixed or budget clock')

    center = getattr(cfg, 'cache_center', 'off')
    if center != 'off':
        # The original fast path can skip a check. Use the next eligible check
        # as a causal horizon, without forcing that check to refresh.
        risk_horizon = (getattr(cfg, 'clock_mode', None) is None and cfg.expiry_shortcut
                        and center == 'history' and not history_stride and branch == 'joint'
                        and cfg.clock_period == controller.risk_check_interval)
        if not risk_horizon and (cfg.clock_mode != 'fixed' or cfg.phase != 0 or branch != 'joint'):
            raise ValueError('Centering needs a periodic schedule or a known risk-check horizon')
        from interval_v7 import graph_position, history_position
        if center not in ('graph', 'history', 'both'):
            raise ValueError(center)

    def history_at(t):
        k = min(t-start, length)
        history = trace[:, t-k+1:t+1, :, :6].transpose(1, 2)
        if k < length:
            history = torch.cat((hist0[..., k:, :], history), dim=-2)
        if center in ('history', 'both'):
            history = history_position(history, v, t, terminal, cfg.clock_period, history_stride, data.time_unit)
        return history.masked_fill(history.isnan(), 0.)

    for t in range(start, terminal):
        history_due = False
        if adaptive is not None:
            action = 'reuse'
            if adaptive.check(t):
                action = adaptive.decide(t, trace[0, t].cpu().numpy())
            check = action == 'joint'
            history_due = action == 'history'
        elif interaction is not None:
            check = interaction.due(t, p, v, data.time_unit)
        elif clock is not None:
            check = t in clock
        else:
            check = t == start or t % controller.risk_check_interval == 0
        if check:
            check_frames.append(t)
            # The age test can prove the decision before computing any drift scores.
            # In an empty scene, no refresh is recorded and an open event queue is cleared.
            expired = cfg.expiry_shortcut and controller.global_expiry_due(t)
            if interaction is not None or clock is not None or expired or cfg.fixed_clock:
                expired_checks += int(expired)
                mask = torch.isfinite(p).all(-1)
                refresh = bool(mask.any())
                if controller.pending_event_mask is not None:
                    controller.pending_event_mask.zero_()
                controller.stats.risk_checks += int(expired)
                controller.stats.refreshed_targets += int(mask.sum())
                controller.stats.forced_targets += int((mask & entry[:, t]).sum())
            else:
                goal = force(sf, model.tau)
                # strict_coverage=False: observe only updates an unused entry_age counter.
                mask, refresh = controller.risk_budget_refresh_mask(t, p, v, a, goal,
                                                                   entry[:, t], geom[3], geom[4])
            if refresh:
                refresh_frames.append(t)
                # Reconstruct the last H states once per refresh instead of shifting H at every tick.
                history = history_at(t)
                # The outer risk clock creates update opportunities. Branch ages are independent.
                full = (branch == 'joint' or encoded is None or
                        t - spatial_frames[-1] >= 2 * controller.max_cache_age or
                        (len(refresh_frames) > 2 and spatial_frames[-1] < refresh_frames[-2]))
                if not full and branch != 'skip':
                    # Counterfactual decoder response: only the history changes, same x and graph.
                    old = decoder(a, goal) if branch == 'guard' else None
                    temporal = history_context(model.pre_model, encoded, history)
                    history_frames.append(t)
                    decoder.refresh(temporal)
                    if branch == 'guard':
                        delta = torch.linalg.vector_norm(decoder(a, goal) - old, dim=-1)
                        h = controller.risk_check_interval
                        score = delta.masked_fill(~mask, 0.).amax() * (0.5 * data.time_unit**2 * h * (h+1))
                        drift_scores.append(float(score))
                        full = not drift_scores[-1] <= cfg.branch_budget
                if full:
                    spatial_frames.append(t)
                    # Only the representation inserted into the cache is projected.
                    # Dynamics, goals, injections, event times and recorded positions stay live.
                    graph_p = p
                    if center in ('graph', 'both'):
                        graph_p = graph_position(p, v, t, terminal, cfg.clock_period, data.time_unit)
                    curr = torch.cat((graph_p, v, a), -1)
                    sources = controller.source_closure(mask, geom[3], geom[4], controller.dependency_layers)
                    *geom, _ = _refresh_target_geometry(ped, graph_p, v, a, dst, data.obstacles, sources, *geom, cfg)
                    context = (curr, geom[4], sf, geom[3], history, data.obstacles, geom[5], geom[6])
                    encoded = encoder(context)
                    history_frames.append(t)
                    decoder.refresh(encoded[-1])
                    if correction:
                        decoder.transport.refresh(encoded, history)
                count = int(mask.sum()) if full else 0
                # This tracks outer opportunities only. Count actual branch calls below.
                controller.record_refresh(t, p, v, a, mask, count, count*geom[3].size(-1),
                                          neigh_index=geom[3], neigh_mask=geom[4],
                                          goal_force=force(sf, model.tau) if remember_goal else None)
        # Repeat the temporal branch on its own clock without updating the cached graph.
        if history_due or (history_stride and t % history_stride == 0 and encoded is not None and history_frames[-1] != t):
            decoder.refresh(history_context(model.pre_model, encoded, history_at(t)))
            history_frames.append(t)
        if cfg.graph_rollout and t > start + 2:
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    step()
            graph.replay()
        else:
            step()
    pos, vel, acc, dest_force, ped_force = [x.contiguous() for x in trace[:, :-1].split(2, dim=-1)]
    valid = ~pos[..., 0].isnan()
    valid[:, :start+1] |= data.mask_p[:, :start+1].bool()
    valid[:, :start] = data.mask_p[:, :start].bool()
    counted = torch.isfinite(pos[:, start:]).all(-1)
    counted[:, [t-start for t in check_frames]] = False
    controller.stats.reused_targets += int(counted.sum())
    controller.stats.total_steps = terminal-start
    model.last_refresh_stats = dict(controller.summary(), refresh_frames=refresh_frames,
                                    graph_rollout=cfg.graph_rollout, split_decoder=cfg.split_decoder)
    stats = model.last_refresh_stats
    if adaptive is not None:
        stats['state_decisions'] = adaptive.log
    if clock is not None:
        stats['scheduled_frames'] = sorted(clock)
    if interaction is not None:
        stats['scheduled_frames'] = interaction.slots
        stats['approach_decisions'] = interaction.decisions
    stats.update(expired_checks=expired_checks, fixed_clock=cfg.fixed_clock,
                 drift_statistics_scope='evaluated checks only', trim_terminal=cfg.trim_terminal, capture_encoder=cfg.capture_encoder,
                 branch_policy=branch, spatial_frames=spatial_frames, history_frames=history_frames,
                 model_calls=len(spatial_frames), history_calls=len(history_frames),
                 outer_opportunities=len(refresh_frames), drift_scores=drift_scores,
                 branch_budget=cfg.branch_budget if branch == 'guard' else None)
    dst0 = data.destination.squeeze(0)
    return (RawData(pos[0], vel[0], acc[0], dst0, dst0, data.obstacles[0], valid[0].float(),
                    meta_data=data.meta_data), dest_force, ped_force)


def rollout(model, data, start):
    if not model.config.graph_rollout:
        return simulate_depth(model, data, start)
    # The first three real ticks warm the step kernels on the capture stream.
    stream = torch.cuda.Stream(device=data.position.device)
    caller = torch.cuda.current_stream()
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        out = simulate_depth(model, data, start)
    caller.wait_stream(stream)
    return out
