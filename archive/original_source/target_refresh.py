from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from on_demand import observation_coverage_bound


@dataclass
class TargetRefreshStats:
    policy: str
    coverage_bound: int
    total_steps: int = 0
    model_calls: int = 0
    refreshed_targets: int = 0
    reused_targets: int = 0
    forced_targets: int = 0
    threshold_targets: int = 0
    local_source_nodes: int = 0
    local_edges: int = 0

    def as_dict(self) -> dict[str, int | float | str]:
        total_targets = self.refreshed_targets + self.reused_targets
        return {
            "policy": self.policy,
            "coverage_bound": self.coverage_bound,
            "total_steps": self.total_steps,
            "model_calls": self.model_calls,
            "refreshed_targets": self.refreshed_targets,
            "reused_targets": self.reused_targets,
            "forced_targets": self.forced_targets,
            "threshold_targets": self.threshold_targets,
            "local_source_nodes": self.local_source_nodes,
            "local_edges": self.local_edges,
            "refresh_target_fraction": (
                self.refreshed_targets / total_targets if total_targets else 0.0
            ),
        }


class TargetRefreshController:
    """Per-target refresh scheduler with graph dependency propagation."""

    def __init__(
        self,
        policy: str = "target_adaptive",
        refresh_interval: int = 8,
        position_threshold: float = 1.0,
        velocity_threshold: float = 1.5,
        acceleration_threshold: float = 1.5,
        min_refresh_interval: int = 2,
        strict_coverage: bool = False,
        history_length: int = 8,
        query_intervals: Iterable[int] = (8, 8, 9),
        cache_count: int = 2,
        dependency_layers: int = 2,
    ) -> None:
        self.policy = policy
        self.refresh_interval = max(1, int(refresh_interval))
        self.position_threshold = float(position_threshold)
        self.velocity_threshold = float(velocity_threshold)
        self.acceleration_threshold = float(acceleration_threshold)
        self.min_refresh_interval = max(1, int(min_refresh_interval))
        self.strict_coverage = bool(strict_coverage)
        self.dependency_layers = max(1, int(dependency_layers))
        self.coverage_bound = observation_coverage_bound(
            history_length, query_intervals, cache_count
        )
        self.last_refresh_step: torch.Tensor | None = None
        self.last_position: torch.Tensor | None = None
        self.last_velocity: torch.Tensor | None = None
        self.last_acceleration: torch.Tensor | None = None
        self.entry_age: torch.Tensor | None = None
        self.stats = TargetRefreshStats(policy=policy, coverage_bound=self.coverage_bound)

    @classmethod
    def from_config(cls, config, device: torch.device | None = None):
        return cls(
            policy=getattr(config, "refresh_policy", "target_adaptive"),
            refresh_interval=getattr(config, "refresh_interval", 8),
            position_threshold=getattr(config, "refresh_pos_threshold", 1.0),
            velocity_threshold=getattr(config, "refresh_vel_threshold", 1.5),
            acceleration_threshold=getattr(config, "refresh_acc_threshold", 1.5),
            min_refresh_interval=getattr(config, "refresh_min_interval", 2),
            strict_coverage=getattr(config, "strict_coverage", False),
            history_length=getattr(config, "num_history_feature", 8),
            query_intervals=getattr(config, "query_intervals", (8, 8, 9)),
            cache_count=getattr(config, "cache_count", 2),
            dependency_layers=getattr(config, "refresh_dependency_layers",
                getattr(config, "dependency_layers", getattr(config, "egnn_layers", 2)),
            ),
        )

    def _ensure_state(self, position: torch.Tensor) -> None:
        batch, nodes = position.shape[:2]
        device = position.device
        if self.last_refresh_step is None:
            self.last_refresh_step = torch.full(
                (batch, nodes), -10**9, dtype=torch.long, device=device
            )
            self.last_position = torch.zeros_like(position)
            self.last_velocity = torch.zeros_like(position)
            self.last_acceleration = torch.zeros_like(position)
            self.entry_age = torch.full(
                (batch, nodes), self.coverage_bound, dtype=torch.long, device=device
            )

    def observe(
        self,
        step: int,
        position: torch.Tensor,
        new_entries: torch.Tensor,
    ) -> None:
        self._ensure_state(position)
        active = torch.isfinite(position).all(dim=-1)
        self.entry_age = torch.where(
            active,
            self.entry_age + 1,
            torch.full_like(self.entry_age, self.coverage_bound),
        )
        new_entries = new_entries.to(device=position.device, dtype=torch.bool) & active
        self.entry_age = torch.where(
            new_entries, torch.zeros_like(self.entry_age), self.entry_age
        )
        if step == 0:
            self.entry_age = torch.where(
                active & ~new_entries,
                torch.full_like(self.entry_age, self.coverage_bound),
                self.entry_age,
            )

    @staticmethod
    def _reverse_closure(
        seed: torch.Tensor,
        neigh_index: torch.Tensor,
        neigh_mask: torch.Tensor,
        layers: int,
    ) -> torch.Tensor:
        batch, nodes = seed.shape
        safe_index = neigh_index.clamp_min(0).clamp_max(nodes - 1)
        valid_edges = neigh_mask.bool() & (neigh_index >= 0) & (neigh_index < nodes)
        impacted = seed.clone()
        frontier = seed.clone()
        for _ in range(max(1, int(layers))):
            source_changed = torch.gather(
                frontier.unsqueeze(1).expand(-1, nodes, -1), 2, safe_index
            )
            incoming = (source_changed & valid_edges).any(dim=-1)
            frontier = incoming & ~impacted
            impacted |= incoming
        return impacted

    def target_refresh_mask(
        self,
        step: int,
        position: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor,
        new_entries: torch.Tensor,
        neigh_index: torch.Tensor,
        neigh_mask: torch.Tensor,
    ) -> torch.Tensor:
        self.stats.total_steps += 1
        self._ensure_state(position)
        active = torch.isfinite(position).all(dim=-1)
        new_entries = new_entries.to(device=position.device, dtype=torch.bool) & active

        if self.policy == "baseline":
            seed = active
        elif self.last_refresh_step is None:
            seed = active
        else:
            age = step - self.last_refresh_step
            seed = active & (age >= self.refresh_interval)
            if self.policy in {"target_adaptive", "target_periodic"}:
                eligible = active & (age >= self.min_refresh_interval)
                pos_delta = torch.linalg.vector_norm(
                    position - self.last_position, dim=-1
                )
                vel_delta = torch.linalg.vector_norm(
                    velocity - self.last_velocity, dim=-1
                )
                acc_delta = torch.linalg.vector_norm(
                    acceleration - self.last_acceleration, dim=-1
                )
                threshold = eligible & (
                    (pos_delta > self.position_threshold)
                    | (vel_delta > self.velocity_threshold)
                    | (acc_delta > self.acceleration_threshold)
                )
                if self.policy == "target_adaptive":
                    seed |= threshold
                    self.stats.threshold_targets += int(threshold.sum().item())

            seed |= new_entries
            if self.strict_coverage:
                seed |= active & (self.entry_age < self.coverage_bound)

        refreshed = self._reverse_closure(
            seed, neigh_index, neigh_mask, self.dependency_layers
        ) & active
        self.stats.forced_targets += int((refreshed & new_entries).sum().item())
        self.stats.refreshed_targets += int(refreshed.sum().item())
        self.stats.reused_targets += int((active & ~refreshed).sum().item())
        return refreshed

    def record_refresh(
        self,
        step: int,
        position: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor,
        refreshed: torch.Tensor,
        source_nodes: int = 0,
        local_edges: int = 0,
    ) -> None:
        self._ensure_state(position)
        refreshed = refreshed.bool()
        self.last_refresh_step = torch.where(
            refreshed,
            torch.full_like(self.last_refresh_step, int(step)),
            self.last_refresh_step,
        )
        self.last_position = torch.where(
            refreshed.unsqueeze(-1), position.detach(), self.last_position
        )
        self.last_velocity = torch.where(
            refreshed.unsqueeze(-1), velocity.detach(), self.last_velocity
        )
        self.last_acceleration = torch.where(
            refreshed.unsqueeze(-1), acceleration.detach(), self.last_acceleration
        )
        self.stats.model_calls += 1
        self.stats.local_source_nodes += int(source_nodes)
        self.stats.local_edges += int(local_edges)

    def summary(self) -> dict[str, int | float | str]:
        return self.stats.as_dict()


def build_local_subgraph(
    neigh_index: torch.Tensor,
    neigh_mask: torch.Tensor,
    target_mask: torch.Tensor,
    layers: int,
):
    """Build a compact one-batch subgraph for selected target rows."""
    if neigh_index.ndim != 3 or target_mask.ndim != 2:
        raise ValueError("local subgraph expects [B,N,K] and [B,N] tensors")
    if neigh_index.shape[0] != 1 or target_mask.shape[0] != 1:
        raise ValueError("local subgraph currently supports batch size one")

    nodes = neigh_index.shape[1]
    target = torch.nonzero(target_mask[0], as_tuple=False).flatten()
    if target.numel() == 0:
        return None

    safe_index = neigh_index[0].clamp_min(0).clamp_max(nodes - 1)
    valid_edges = neigh_mask[0].bool() & (neigh_index[0] >= 0) & (neigh_index[0] < nodes)
    source = target
    frontier = target
    for _ in range(max(1, int(layers))):
        next_nodes = safe_index[frontier][valid_edges[frontier]]
        if next_nodes.numel() == 0:
            break
        frontier = torch.unique(next_nodes)
        source = torch.unique(torch.cat((source, frontier)))

    mapping = torch.full((nodes,), -1, dtype=torch.long, device=neigh_index.device)
    mapping[source] = torch.arange(source.numel(), device=neigh_index.device)
    local_index = mapping[neigh_index[0, source].clamp_min(0).clamp_max(nodes - 1)]
    local_mask = valid_edges[source] & (local_index >= 0)
    local_index = local_index.clamp_min(0)
    target_local = mapping[target]
    return source, target_local, local_index.unsqueeze(0), local_mask.unsqueeze(0)


def build_local_inputs(
    x: torch.Tensor,
    beta: torch.Tensor,
    context: tuple,
    target_mask: torch.Tensor,
    layers: int,
):
    """Slice per-agent inputs and remap pedestrian edges for local inference."""
    graph = build_local_subgraph(context[3], context[1], target_mask, layers)
    if graph is None:
        return None
    source, target_local, local_index, local_mask = graph

    def rows(value):
        return value[:, source, ...]

    local_context = [
        rows(context[0]),
        local_mask,
        rows(context[2]),
        local_index,
        rows(context[4]),
    ]
    if len(context) >= 8:
        obstacle_features = context[5]
        if obstacle_features.ndim >= 2 and obstacle_features.shape[1] == context[0].shape[1]:
            obstacle_features = rows(obstacle_features)
        obstacle_index = context[6][:, source, ...]
        obstacle_mask = context[7][:, source, ...]
        local_context.extend([obstacle_features, obstacle_index, obstacle_mask])

    return x[:, source, ...], beta, tuple(local_context), target_local, source


def run_local_model(
    model,
    x: torch.Tensor,
    beta: torch.Tensor,
    context: tuple,
    target_mask: torch.Tensor,
    layers: int,
):
    inputs = build_local_inputs(x, beta, context, target_mask, layers)
    if inputs is None:
        return torch.zeros_like(x), 0, 0
    local_x, local_beta, local_context, target_local, source = inputs
    local_output = model(
        x=local_x,
        beta=local_beta,
        context=local_context,
        nei_list=None,
        t=None,
    )
    if isinstance(local_output, tuple):
        local_output = local_output[0]
    output = torch.zeros_like(x)
    output[:, target_mask[0], :] = local_output[:, target_local, :]
    local_edges = int(local_context[3].shape[-1] * source.numel())
    return output, int(source.numel()), local_edges

