"""SPDiff inference bridge for the two released denoisers (batch-one physical rollout)."""

import torch


class FactoredSampler:
    """Reuse history and compute conditional graph features for every beta in a batch.
    The reverse chain and its random draws remain sequential. Cross-frame reuse is opt-in.
    """

    def __init__(self, diffusion, mode="batched", refresh=None, fresh_history=False):
        self.fresh_history = fresh_history
        self.history_period = None
        self.history_step = 0
        self.proxy = None
        self.plain = False
        self.receivers = False
        self.response = False
        self.zero = False
        if refresh is not None and mode != "batched":
            raise ValueError("Temporal reuse requires the batched encoder")
        self.refresh = refresh
        self.cache = None
        self.diffusion = diffusion
        self.mode = mode
        assert mode in ("batched", "history", "serial")

    def __call__(
        self,
        context,
        curr=None,
        bestof=True,
        point_dim=2,
        timestep=0.08,
        ret_traj=False,
    ):
        model = self.diffusion
        net = model.net
        if torch.is_grad_enabled() or model.training or net.training:
            raise RuntimeError("This sampler requires eval and disabled gradients")
        if context[0].shape[0] != 1 or ret_traj or point_dim != 2:
            raise ValueError(
                "Expected one scene and final two-dimensional accelerations"
            )
        gc = (
            net.__class__.__name__
            == "Diffuser_ped_inter_geometric_cond_w_obs_w_history"
        )
        if (
            not gc
            and net.__class__.__name__ != "Diffuser_ped_inter_geometric_cond_w_history"
        ):
            raise TypeError(type(net))
        sched = model.var_sched
        k, n = sched.num_steps, context[0].size(1)
        x = (torch.randn if bestof else torch.zeros)((1, n, 2)).to(context[0].device)

        def tile(z):
            return z.expand(k, *z.shape[1:])

        fresh = self.refresh is None or self.refresh(context[0])
        # The V16 control updates the spatial graph on EVERY frame. Only the
        # personal LSTM uses an anchored proxy between exact evaluations.
        update_history = fresh or self.fresh_history
        if self.history_period is not None:
            assert self.refresh is None and self.proxy is not None and not self.plain
            update_history = self.history_step % self.history_period == 0
            self.history_step += 1
        if update_history:
            h = net.dropout1(net.relu1(net.history_encoder(context[4])))
            _, (h, _) = net.history_LSTM(h.flatten(0, 1))
            h = net.lstm_output(h.reshape(1, n, -1))
        if self.proxy is not None:
            z = self.proxy(context[4].nan_to_num().flatten(-2))
            if update_history:
                self.proxy_anchor = z
                self.h_anchor = h
            h = z if self.plain else self.h_anchor + (z - self.proxy_anchor)
        sf = context[2]
        mag = sf[..., :2].norm(dim=-1, keepdim=True)
        direction = sf[..., :2] / torch.where(mag == 0, 0.1, mag)
        force = (sf[..., -1:] * direction - sf[..., 2:4]) / net.tau
        beta = sched.betas[1:].view(k, 1, 1).expand(-1, n, 1)
        time = torch.cat([beta, beta.sin(), beta.cos()], -1)

        def encode(emb, expand):
            get = tile if expand else lambda z: z
            ped = net.egnn([get(context[i]) for i in (0, 1, 3)], emb)
            pieces = [get(h), ped] if gc else [ped, get(h)]
            if gc and net.has_obstacles:
                pieces.append(
                    net.egnn_obs([get(context[i]) for i in (0, 5, 7, 6)], emb)
                )
            return torch.cat(pieces, -1)

        if self.mode == "batched":
            if fresh:
                if self.response:
                    from response_v11 import Tangent, state_norms

                    nodes = [Tangent(net.egnn)]
                    if gc and net.has_obstacles:
                        nodes.append(Tangent(net.egnn_obs))
                    try:
                        features = encode(time, True)
                    finally:
                        for b in nodes:
                            b.close()
                    live = torch.isfinite(context[0][..., :2]).all(-1, keepdim=True)
                    self.J = torch.cat([b.jac for b in nodes], -1).masked_fill(
                        ~live.unsqueeze(-1), 0.0
                    )
                    self.s = state_norms(
                        context[0][..., 2:4], context[0][..., 4:6]
                    ).nan_to_num()
                elif self.receivers:
                    from message_v10 import Receiver

                    self.nodes = [Receiver(net.egnn, n, time, batch=k)]
                    if gc and net.has_obstacles:
                        self.nodes.append(Receiver(net.egnn_obs, n, time, batch=k))
                    try:
                        features = encode(time, True)
                    finally:
                        for b in self.nodes:
                            b.close()
                    live = torch.isfinite(context[0][..., :2]).all(-1, keepdim=True)
                    for b in self.nodes:
                        for buf in b.buffers:
                            if self.zero:
                                buf.zero_()
                            else:
                                buf.masked_fill_(~live, 0.0)
                    self.cached_h = h.masked_fill(~live, 0.0)
                else:
                    features = encode(time, True)
                if self.refresh is not None:
                    # No stale NaNs for an empty slot becoming a real pedestrian.
                    active = torch.isfinite(context[0][..., :2]).all(-1, keepdim=True)
                    self.cache = features.masked_fill(~active, 0.0)
            else:
                if self.cache is None:
                    raise RuntimeError("First physical step must refresh")
                features = self.cache
                # Keep the personal dynamics current and reuse only social/obstacle context.
                if self.response:
                    from response_v11 import state_norms

                    width = h.size(-1)
                    delta = (
                        state_norms(context[0][..., 2:4], context[0][..., 4:6]) - self.s
                    )
                    state = features[..., width:] if gc else features[..., :-width]
                    y = (
                        state
                        + self.J[..., 0, :] * delta[..., :1]
                        + self.J[..., 1, :] * delta[..., 1:]
                    )
                    features = torch.cat((tile(h), y) if gc else (y, tile(h)), -1)
                elif self.receivers:
                    state = tile(context[0])
                    node = [
                        b.current(state[..., 2:4], state[..., 4:6], time)
                        for b in self.nodes
                    ]
                    hist = tile(
                        h
                        if self.fresh_history or self.proxy is not None
                        else self.cached_h
                    )
                    features = torch.cat([hist] + node if gc else node + [hist], -1)
                elif self.fresh_history or self.proxy is not None:
                    width = h.size(-1)
                    parts = (
                        (tile(h), features[..., width:])
                        if gc
                        else (features[..., :-width], tile(h))
                    )
                    features = torch.cat(parts, -1)
        for t in range(k, 0, -1):
            z = torch.randn_like(x) if t > 1 else torch.zeros_like(x)
            emb = time[t - 1 : t]
            ctx = features[t - 1 : t] if self.mode == "batched" else encode(emb, False)
            dynamic = net.dropout_in(net.relu(net.input_embedding_layer_spatial(x)))
            pred = (
                net.decode_ped1(
                    net.relu2(net.concat_ped1(torch.cat((ctx, dynamic, emb), -1)))
                )
                + force
            )
            mean, var = model.p_mean_variance(pred, x, t)
            prev = x
            x = mean + var.sqrt() * z
            if self.mode == "history":
                prev.cpu()  # retain upstream transfer for this control
        return x.squeeze()
