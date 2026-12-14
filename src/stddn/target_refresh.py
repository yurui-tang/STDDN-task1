from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from on_demand import observation_coverage_bound


SAFE_TARGET_POLICIES = {"target_adaptive_safe"}
ERROR_BUDGET_FEATURE_POLICIES = {"error_budget_feature_sparse"}
RISK_BUDGET_GLOBAL_FEATURE_POLICIES = {"risk_budget_global_feature_sparse"}
RISK_BUDGET_FEATURE_POLICIES = {"risk_budget_feature_sparse"} | RISK_BUDGET_GLOBAL_FEATURE_POLICIES
TARGET_POLICIES = {"target_adaptive", "target_periodic", "paper_sparse", "paper_feature_sparse", "paper_feature_sparse_local", "paper_feature_sparse_local_full_decode"} | SAFE_TARGET_POLICIES | ERROR_BUDGET_FEATURE_POLICIES | RISK_BUDGET_FEATURE_POLICIES


@dataclass
class TargetRefreshStats:
    policy: str
    coverage_bound: int
    max_cache_age: int
    dependency_layers: int
    total_steps: int = 0
    model_calls: int = 0
    refreshed_targets: int = 0
    reused_targets: int = 0
    forced_targets: int = 0
    threshold_targets: int = 0
    graph_change_targets: int = 0
    error_trigger_targets: int = 0
    risk_trigger_targets: int = 0
    max_error_bound: float = 0.0
    max_context_risk: float = 0.0
    local_source_nodes: int = 0
    local_edges: int = 0
    max_observed_age: int = 0
    graph_risk_checks: int = 0
    deferred_event_targets: int = 0
    risk_checks: int = 0

    def as_dict(self) -> dict[str, int | float | str]:
        total_targets = self.refreshed_targets + self.reused_targets
        return {
            "policy": self.policy,
            "coverage_bound": self.coverage_bound,
            "max_cache_age": self.max_cache_age,
            "dependency_layers": self.dependency_layers,
            "total_steps": self.total_steps,
            "model_calls": self.model_calls,
            "refreshed_targets": self.refreshed_targets,
            "reused_targets": self.reused_targets,
            "forced_targets": self.forced_targets,
            "threshold_targets": self.threshold_targets,
            "graph_change_targets": self.graph_change_targets,
            "error_trigger_targets": self.error_trigger_targets,
            "risk_trigger_targets": self.risk_trigger_targets,
            "max_error_bound": self.max_error_bound,
            "max_context_risk": self.max_context_risk,
            "local_source_nodes": self.local_source_nodes,
            "local_edges": self.local_edges,
            "max_observed_age": self.max_observed_age,
            "graph_risk_checks": self.graph_risk_checks,
            "deferred_event_targets": self.deferred_event_targets,
            "risk_checks": self.risk_checks,
            "refresh_target_fraction": (
                self.refreshed_targets / total_targets if total_targets else 0.0
            ),
        }


class TargetRefreshController:
    """Per-target refresh scheduler with bounded cache age and graph closure."""

    def __init__(
        self,
        policy: str = "target_adaptive",
        refresh_interval: int = 8,
        max_cache_age: int | None = None,
        position_threshold: float = 1.0,
        velocity_threshold: float = 1.5,
        acceleration_threshold: float = 1.5,
        min_refresh_interval: int = 2,
        strict_coverage: bool = False,
        history_length: int = 8,
        query_intervals: Iterable[int] = (8, 8, 9),
        schedule_intervals: Iterable[int] | None = None,
        cache_count: int = 2,
        dependency_layers: int | None = None,
        egnn_layers: int = 2,
        position_error_budget: float = 0.01,
        drift_position_weight: float = 0.0,
        drift_velocity_weight: float = 0.0,
        drift_acceleration_weight: float = 0.25,
        drift_goal_weight: float = 1.0,
        graph_risk_weight: float = 0.25,
        time_step: float = 0.08,
        event_batch_interval: int = 1,
        graph_check_interval: int = 1,
        risk_check_interval: int = 1,
        safety_distance: float = 0.5,
        safety_risk_weight: float = 0.0,
    ) -> None:
        self.policy = policy
        self.refresh_interval = max(1, int(refresh_interval))
        requested_age = (
            self.refresh_interval
            if max_cache_age is None
            else int(max_cache_age)
        )
        self.max_cache_age = max(1, requested_age)
        self.position_threshold = float(position_threshold)
        self.velocity_threshold = float(velocity_threshold)
        self.acceleration_threshold = float(acceleration_threshold)
        self.min_refresh_interval = max(1, int(min_refresh_interval))
        self.strict_coverage = bool(strict_coverage)
        self.position_error_budget = float(position_error_budget)
        self.drift_position_weight = float(drift_position_weight)
        self.drift_velocity_weight = float(drift_velocity_weight)
        self.drift_acceleration_weight = float(drift_acceleration_weight)
        self.drift_goal_weight = float(drift_goal_weight)
        self.graph_risk_weight = float(graph_risk_weight)
        self.time_step = float(time_step)
        self.event_batch_interval = max(1, int(event_batch_interval))
        self.graph_check_interval = max(1, int(graph_check_interval))
        self.risk_check_interval = max(1, int(risk_check_interval))
        self.safety_distance = max(0.0, float(safety_distance))
        self.safety_risk_weight = max(0.0, float(safety_risk_weight))
        requested_layers = egnn_layers if dependency_layers is None else dependency_layers
        self.dependency_layers = max(1, int(requested_layers))
        coverage_intervals = tuple(max(1, int(v)) for v in query_intervals) or (self.refresh_interval,)
        self.query_intervals = (
            tuple(max(1, int(v)) for v in schedule_intervals)
            if schedule_intervals is not None
            else coverage_intervals
        ) or (self.refresh_interval,)
        self.query_cursor = 0
        self.coverage_bound = observation_coverage_bound(
            history_length, coverage_intervals, cache_count
        )
        self.last_refresh_step: torch.Tensor | None = None
        self.global_last_refresh_step: int | None = None
        self.pending_event_mask: torch.Tensor | None = None
        self.paper_global_refresh_requested = False
        self.last_position: torch.Tensor | None = None
        self.last_velocity: torch.Tensor | None = None
        self.last_acceleration: torch.Tensor | None = None
        self.last_goal_force: torch.Tensor | None = None
        self.entry_age: torch.Tensor | None = None
        self.last_neigh_index: torch.Tensor | None = None
        self.last_neigh_mask: torch.Tensor | None = None
        self.stats = TargetRefreshStats(
            policy=policy,
            coverage_bound=self.coverage_bound,
            max_cache_age=self.max_cache_age,
            dependency_layers=self.dependency_layers,
        )

    @classmethod
    def from_config(cls, config, device: torch.device | None = None):
        policy = getattr(config, "refresh_policy", "target_adaptive")
        egnn_layers = int(getattr(config, "egnn_layers", 2))
        dependency_layers = getattr(config, "refresh_dependency_layers", None)
        if dependency_layers in (None, 0):
            dependency_layers = egnn_layers
        default_age = 4 if policy in SAFE_TARGET_POLICIES else None
        max_cache_age = getattr(config, "max_cache_age", default_age)
        return cls(
            policy=policy,
            refresh_interval=getattr(config, "refresh_interval", 8),
            max_cache_age=max_cache_age,
            position_threshold=getattr(config, "refresh_pos_threshold", 1.0),
            velocity_threshold=getattr(config, "refresh_vel_threshold", 1.5),
            acceleration_threshold=getattr(config, "refresh_acc_threshold", 1.5),
            min_refresh_interval=getattr(config, "refresh_min_interval", 2),
            strict_coverage=getattr(config, "strict_coverage", False),
            history_length=getattr(config, "num_history_feature", 8),
            query_intervals=getattr(config, "query_intervals", (8, 8, 9)),
            schedule_intervals=getattr(config, "refresh_schedule_intervals", None),
            cache_count=getattr(config, "cache_count", 2),
            dependency_layers=dependency_layers,
            egnn_layers=egnn_layers,
            position_error_budget=getattr(config, "position_error_budget", 0.01),
            drift_position_weight=getattr(config, "drift_position_weight", 0.0),
            drift_velocity_weight=getattr(config, "drift_velocity_weight", 0.0),
            drift_acceleration_weight=getattr(config, "drift_acceleration_weight", 0.25),
            drift_goal_weight=getattr(config, "drift_goal_weight", 1.0),
            graph_risk_weight=getattr(config, "graph_risk_weight", 0.25),
            time_step=getattr(config, "time_unit", 0.08),
            event_batch_interval=getattr(config, "risk_event_interval", 1),
            graph_check_interval=getattr(config, "risk_graph_interval", 1),
            risk_check_interval=getattr(config, "risk_check_interval", 1),
            safety_distance=getattr(config, "safety_distance", 0.5),
            safety_risk_weight=getattr(config, "safety_risk_weight", 0.0),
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
            self.last_goal_force = torch.zeros_like(position)
            self.entry_age = torch.full(
                (batch, nodes), self.coverage_bound, dtype=torch.long, device=device
            )
            self.pending_event_mask = torch.zeros(
                (batch, nodes), dtype=torch.bool, device=device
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

    @staticmethod
    def source_closure(
        target: torch.Tensor,
        neigh_index: torch.Tensor,
        neigh_mask: torch.Tensor,
        layers: int,
    ) -> torch.Tensor:
        """Return target rows and their recursively used source rows."""
        batch, nodes = target.shape
        safe_index = neigh_index.clamp_min(0).clamp_max(nodes - 1)
        valid_edges = neigh_mask.bool() & (neigh_index >= 0) & (neigh_index < nodes)
        closure = target.clone()
        frontier = target.clone()
        for _ in range(max(1, int(layers))):
            edge_from_frontier = valid_edges & frontier.unsqueeze(-1)
            next_nodes_int = torch.zeros(
                (batch, nodes), dtype=torch.long, device=closure.device
            )
            next_nodes_int.scatter_reduce_(
                1,
                safe_index.reshape(batch, -1),
                edge_from_frontier.to(dtype=torch.long).reshape(batch, -1),
                reduce="amax",
                include_self=False,
            )
            next_nodes = next_nodes_int.bool()
            frontier = next_nodes & ~closure
            closure |= next_nodes
        return closure

    def _graph_changed(
        self,
        neigh_index: torch.Tensor,
        neigh_mask: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        if self.last_neigh_index is None or self.last_neigh_mask is None:
            return torch.zeros_like(active)
        changed = (neigh_index != self.last_neigh_index).any(dim=-1)
        changed |= neigh_mask.bool().ne(self.last_neigh_mask.bool()).any(dim=-1)
        return changed & active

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

        if self.policy in {"paper_sparse", "paper_feature_sparse", "paper_feature_sparse_local", "paper_feature_sparse_local_full_decode"}:
            next_interval = self.query_intervals[self.query_cursor % len(self.query_intervals)]
            due = (
                self.global_last_refresh_step is None
                or step - self.global_last_refresh_step >= next_interval
            )
            self.paper_global_refresh_requested = bool(due)
            seed = active if due else torch.zeros_like(active)
        elif self.policy == "baseline":
            seed = active
        elif self.last_refresh_step is None:
            seed = active
        else:
            age = step - self.last_refresh_step
            age_limit = self.max_cache_age if self.policy in SAFE_TARGET_POLICIES else self.refresh_interval
            seed = active & (age >= age_limit)
            if self.policy in TARGET_POLICIES:
                threshold_age = 1 if self.policy in SAFE_TARGET_POLICIES else self.min_refresh_interval
                eligible = active & (age >= threshold_age)
                pos_delta = torch.linalg.vector_norm(position - self.last_position, dim=-1)
                vel_delta = torch.linalg.vector_norm(velocity - self.last_velocity, dim=-1)
                acc_delta = torch.linalg.vector_norm(acceleration - self.last_acceleration, dim=-1)
                threshold = eligible & (
                    (pos_delta > self.position_threshold)
                    | (vel_delta > self.velocity_threshold)
                    | (acc_delta > self.acceleration_threshold)
                )
                if self.policy in {"target_adaptive", "target_adaptive_safe"}:
                    seed |= threshold
                    self.stats.threshold_targets += int(threshold.sum().item())
                if self.policy == "target_adaptive_safe":
                    graph_changed = self._graph_changed(neigh_index, neigh_mask, active)
                    seed |= graph_changed
                    self.stats.graph_change_targets += int(graph_changed.sum().item())

            if self.policy != "paper_sparse":
                seed |= new_entries
            if self.policy == "target_adaptive_safe" and bool(new_entries.any().item()):
                # A new pedestrian changes the candidate-neighbor set for other rows.
                seed |= active
            if self.strict_coverage:
                seed |= active & (self.entry_age < self.coverage_bound)

        if self.policy in {"paper_sparse", "paper_feature_sparse", "paper_feature_sparse_local", "paper_feature_sparse_local_full_decode"}:
            # The paper schedule seeds every currently active target. The
            # dependency closure cannot add another active row here, so avoid
            # the dense N x N closure construction on every physical step.
            refreshed = seed
        else:
            refreshed = self._reverse_closure(
                seed, neigh_index, neigh_mask, self.dependency_layers
            ) & active
        self.stats.forced_targets += int((refreshed & new_entries).sum().item())
        self.stats.refreshed_targets += int(refreshed.sum().item())
        self.stats.reused_targets += int((active & ~refreshed).sum().item())
        if self.last_refresh_step is not None and self.last_neigh_index is not None:
            initialized = self.last_refresh_step > -10**8
            observed = active & initialized
            if bool(observed.any().item()):
                age = (step - self.last_refresh_step).clamp_min(0)
                self.stats.max_observed_age = max(
                    self.stats.max_observed_age, int(age[observed].max().item())
                )
        return refreshed

    def error_budget_refresh_mask(
        self,
        step: int,
        position: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor,
        goal_force: torch.Tensor,
        new_entries: torch.Tensor,
        neigh_index: torch.Tensor,
        neigh_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, bool]:
        """Select a global refresh from a bounded stale-context error estimate."""
        self.stats.total_steps += 1
        self._ensure_state(position)
        active = torch.isfinite(position).all(dim=-1)
        new_entries = new_entries.to(device=position.device, dtype=torch.bool) & active
        initialized = self.last_refresh_step > -10**8
        if not bool(initialized.any().item()):
            error_bound = torch.zeros_like(position[..., 0])
            seed = active
        else:
            age = (step - self.last_refresh_step).clamp_min(0)
            eligible = active & initialized & (age >= self.min_refresh_interval)
            pos_delta = torch.linalg.vector_norm(position - self.last_position, dim=-1)
            vel_delta = torch.linalg.vector_norm(velocity - self.last_velocity, dim=-1)
            acc_delta = torch.linalg.vector_norm(acceleration - self.last_acceleration, dim=-1)
            goal_delta = torch.linalg.vector_norm(goal_force - self.last_goal_force, dim=-1)
            acceleration_drift = (
                self.drift_position_weight * pos_delta
                + self.drift_velocity_weight * vel_delta
                + self.drift_acceleration_weight * acc_delta
                + self.drift_goal_weight * goal_delta
            )
            age_float = age.to(dtype=position.dtype)
            error_bound = (
                0.5
                * (self.time_step ** 2)
                * age_float
                * (age_float + 1.0)
                * acceleration_drift
            )
            seed = eligible & (error_bound > self.position_error_budget)
            seed |= active & (~initialized | (age >= self.max_cache_age))
            seed |= new_entries & eligible
            if self.strict_coverage:
                seed |= active & (self.entry_age < self.coverage_bound)
            self.stats.error_trigger_targets += int(
                (eligible & (error_bound > self.position_error_budget)).sum().item()
            )
            self.stats.max_observed_age = max(
                self.stats.max_observed_age,
                int(age[initialized].max().item()) if bool(initialized.any().item()) else 0,
            )
        self.stats.max_error_bound = max(
            self.stats.max_error_bound,
            float(error_bound.detach().max().item()) if error_bound.numel() else 0.0,
        )
        refresh_now = bool(seed.any().item())
        refreshed = active if refresh_now else torch.zeros_like(active)
        self.stats.refreshed_targets += int(refreshed.sum().item())
        self.stats.reused_targets += int((active & ~refreshed).sum().item())
        self.stats.forced_targets += int((new_entries & refreshed).sum().item())
        return refreshed, refresh_now

    def global_expiry_due(self, step: int) -> bool:
        """Sufficient condition for an unconditional global decision at a check.

        For initialized active rows, last_refresh_step <= global_last_refresh_step.
        For unseen active rows, the event window must be open. A caller must still
        test for a nonempty active set and record the refresh exactly as before.
        """
        if self.policy not in RISK_BUDGET_GLOBAL_FEATURE_POLICIES:
            return False
        last = self.global_last_refresh_step
        return (last is not None and step % self.risk_check_interval == 0 and
                step - last >= max(self.max_cache_age, self.event_batch_interval))

    def risk_budget_refresh_mask(
        self,
        step: int,
        position: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor,
        goal_force: torch.Tensor,
        new_entries: torch.Tensor,
        neigh_index: torch.Tensor,
        neigh_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, bool]:
        """Trigger target refresh from own-state and relative-neighborhood drift.

        The indicator estimates how much the cached interaction context may have
        changed since each target was last encoded. A target is refreshed when
        its kinematic drift or the drift of its cached neighbor relations exceeds
        the position budget. New entries are propagated through the reverse
        message-passing dependency closure before local context encoding.
        """
        self.stats.total_steps += 1
        self._ensure_state(position)
        active = torch.isfinite(position).all(dim=-1)
        new_entries = new_entries.to(device=position.device, dtype=torch.bool) & active
        initialized = self.last_refresh_step > -10**8
        if bool(initialized.any().item()):
            scheduled_check = (
                self.risk_check_interval <= 1
                or step % self.risk_check_interval == 0
            )
            if not scheduled_check:
                self.stats.reused_targets += int(active.sum().item())
                return torch.zeros_like(active), False
            self.stats.risk_checks += 1

        if not bool(initialized.any().item()):
            risk_bound = torch.zeros_like(position[..., 0])
            seed = active
            graph_affected = torch.zeros_like(active)
        else:
            age = (step - self.last_refresh_step).clamp_min(0)
            effective_age = torch.where(initialized, age, torch.zeros_like(age))
            age_float = effective_age.to(dtype=position.dtype)
            eligible = active & initialized & (age >= self.min_refresh_interval)
            pos_delta = torch.nan_to_num(
                torch.linalg.vector_norm(position - self.last_position, dim=-1),
                nan=0.0,
            )
            vel_delta = torch.nan_to_num(
                torch.linalg.vector_norm(velocity - self.last_velocity, dim=-1),
                nan=0.0,
            )
            acc_delta = torch.nan_to_num(
                torch.linalg.vector_norm(acceleration - self.last_acceleration, dim=-1),
                nan=0.0,
            )
            goal_delta = torch.nan_to_num(
                torch.linalg.vector_norm(goal_force - self.last_goal_force, dim=-1),
                nan=0.0,
            )
            kinematic_drift = (
                self.drift_position_weight * pos_delta
                + self.drift_velocity_weight * vel_delta
                + self.drift_acceleration_weight * acc_delta
                + self.drift_goal_weight * goal_delta
            )
            kinematic_bound = (
                0.5
                * (self.time_step ** 2)
                * age_float
                * (age_float + 1.0)
                * kinematic_drift
            )

            graph_check_due = (
                self.graph_check_interval <= 1
                or step % self.graph_check_interval == 0
            )
            if graph_check_due:
                self.stats.graph_risk_checks += 1
                nodes = position.shape[1]
                safe_index = neigh_index.clamp_min(0).clamp_max(nodes - 1)
                neighbor_active = torch.gather(
                    active.unsqueeze(2).expand(-1, -1, safe_index.shape[-1]),
                    1,
                    safe_index,
                )
                neighbor_initialized = torch.gather(
                    initialized.unsqueeze(2).expand(-1, -1, safe_index.shape[-1]),
                    1,
                    safe_index,
                )
                valid_edges = neigh_mask.bool() & neighbor_active & neighbor_initialized
                edge_count = valid_edges.sum(dim=-1).clamp_min(1)

                index4 = safe_index.unsqueeze(-1).expand(-1, -1, -1, position.shape[-1])
                current_neighbor_position = torch.gather(
                    position.unsqueeze(2).expand(-1, -1, safe_index.shape[-1], -1),
                    1,
                    index4,
                )
                cached_neighbor_position = torch.gather(
                    self.last_position.unsqueeze(2).expand(-1, -1, safe_index.shape[-1], -1),
                    1,
                    index4,
                )
                current_neighbor_velocity = torch.gather(
                    velocity.unsqueeze(2).expand(-1, -1, safe_index.shape[-1], -1),
                    1,
                    index4,
                )
                cached_neighbor_velocity = torch.gather(
                    self.last_velocity.unsqueeze(2).expand(-1, -1, safe_index.shape[-1], -1),
                    1,
                    index4,
                )
                current_neighbor_acceleration = torch.gather(
                    acceleration.unsqueeze(2).expand(-1, -1, safe_index.shape[-1], -1),
                    1,
                    index4,
                )
                cached_neighbor_acceleration = torch.gather(
                    self.last_acceleration.unsqueeze(2).expand(-1, -1, safe_index.shape[-1], -1),
                    1,
                    index4,
                )

                relative_position_drift = torch.linalg.vector_norm(
                    (position.unsqueeze(2) - current_neighbor_position)
                    - (self.last_position.unsqueeze(2) - cached_neighbor_position),
                    dim=-1,
                )
                relative_velocity_drift = torch.linalg.vector_norm(
                    (velocity.unsqueeze(2) - current_neighbor_velocity)
                    - (self.last_velocity.unsqueeze(2) - cached_neighbor_velocity),
                    dim=-1,
                )
                relative_acceleration_drift = torch.linalg.vector_norm(
                    (acceleration.unsqueeze(2) - current_neighbor_acceleration)
                    - (self.last_acceleration.unsqueeze(2) - cached_neighbor_acceleration),
                    dim=-1,
                )
                relative_drift = (
                    relative_position_drift
                    + self.time_step * age_float.unsqueeze(-1) * relative_velocity_drift
                    + 0.5
                    * (self.time_step ** 2)
                    * age_float.unsqueeze(-1)
                    * (age_float.unsqueeze(-1) + 1.0)
                    * relative_acceleration_drift
                )
                relative_drift = torch.where(
                    valid_edges, relative_drift, torch.zeros_like(relative_drift)
                )
                edge_bound = relative_drift.sum(dim=-1) / edge_count
                if self.safety_risk_weight > 0.0 and self.safety_distance > 0.0:
                    relative_position = position.unsqueeze(2) - current_neighbor_position
                    relative_velocity = velocity.unsqueeze(2) - current_neighbor_velocity
                    distance = torch.linalg.vector_norm(relative_position, dim=-1)
                    closing_speed = -(relative_position * relative_velocity).sum(dim=-1)
                    closing_speed = closing_speed / distance.clamp_min(1e-6)
                    closing_speed = closing_speed.clamp_min(0.0)
                    predicted_gap = (
                        self.safety_distance
                        - distance
                        + self.time_step * age_float.unsqueeze(-1) * closing_speed
                    ).clamp_min(0.0)
                    safety_bound = torch.where(
                        valid_edges, predicted_gap, torch.zeros_like(predicted_gap)
                    ).sum(dim=-1) / edge_count
                else:
                    safety_bound = torch.zeros_like(edge_bound)
                risk_bound = torch.nan_to_num(
                    kinematic_bound
                    + self.graph_risk_weight * edge_bound
                    + self.safety_risk_weight * safety_bound,
                    nan=0.0,
                    posinf=float("inf"),
                    neginf=0.0,
                )
            else:
                risk_bound = kinematic_bound

            graph_affected = (
                self._reverse_closure(
                    new_entries, neigh_index, neigh_mask, self.dependency_layers
                ) & active
                if bool(new_entries.any().item())
                else torch.zeros_like(active)
            )
            risk_seed = eligible & (risk_bound > self.position_error_budget)
            risk_seed |= active & (effective_age >= self.max_cache_age)
            event_seed = new_entries | graph_affected | (active & ~initialized)
            if self.policy in RISK_BUDGET_GLOBAL_FEATURE_POLICIES:
                pending_events = (
                    self.pending_event_mask & active
                    if self.pending_event_mask is not None
                    else torch.zeros_like(active)
                )
                event_window_open = (
                    self.global_last_refresh_step is None
                    or step - self.global_last_refresh_step >= self.event_batch_interval
                )
                if event_window_open:
                    event_seed = event_seed | pending_events
                    if self.pending_event_mask is not None:
                        self.pending_event_mask.zero_()
                else:
                    if self.pending_event_mask is not None:
                        self.pending_event_mask |= event_seed
                    self.stats.deferred_event_targets += int(event_seed.sum().item())
                    event_seed = torch.zeros_like(event_seed)
                risk_seed |= event_seed
            else:
                risk_seed |= new_entries
                risk_seed |= graph_affected & (eligible | new_entries)
            if self.strict_coverage:
                risk_seed |= active & (self.entry_age < self.coverage_bound)
            seed = risk_seed
            self.stats.risk_trigger_targets += int(
                (eligible & (risk_bound > self.position_error_budget)).sum().item()
            )
            self.stats.error_trigger_targets += int(
                (eligible & (risk_bound > self.position_error_budget)).sum().item()
            )
            self.stats.graph_change_targets += int(graph_affected.sum().item())
            self.stats.max_observed_age = max(
                self.stats.max_observed_age,
                int(age[active & initialized].max().item())
                if bool((active & initialized).any().item()) else 0,
            )

        self.stats.max_error_bound = max(
            self.stats.max_error_bound,
            float(risk_bound.detach().max().item()) if risk_bound.numel() else 0.0,
        )
        self.stats.max_context_risk = self.stats.max_error_bound
        if self.policy in RISK_BUDGET_GLOBAL_FEATURE_POLICIES:
            refreshed = active if bool(seed.any().item()) else torch.zeros_like(active)
        else:
            refreshed = self._reverse_closure(
                seed, neigh_index, neigh_mask, self.dependency_layers
            ) & active
        refresh_now = bool(refreshed.any().item())
        self.stats.refreshed_targets += int(refreshed.sum().item())
        self.stats.reused_targets += int((active & ~refreshed).sum().item())
        self.stats.forced_targets += int((new_entries & refreshed).sum().item())
        return refreshed, refresh_now

    def record_refresh(
        self,
        step: int,
        position: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor,
        refreshed: torch.Tensor,
        source_nodes: int = 0,
        local_edges: int = 0,
        neigh_index: torch.Tensor | None = None,
        neigh_mask: torch.Tensor | None = None,
        goal_force: torch.Tensor | None = None,
    ) -> None:
        # Fixed paper schedules never consult per-target history after the
        # refresh mask is selected. Avoid writing unused full-size cache state
        # on every scheduled refresh.
        if self.policy in {
            "paper_sparse", "paper_feature_sparse",
            "paper_feature_sparse_local", "paper_feature_sparse_local_full_decode",
        }:
            self.stats.model_calls += 1
            if self.paper_global_refresh_requested and bool(refreshed.any().item()):
                if self.global_last_refresh_step is not None:
                    self.query_cursor += 1
                self.global_last_refresh_step = int(step)
            self.paper_global_refresh_requested = False
            self.stats.local_source_nodes += int(source_nodes)
            self.stats.local_edges += int(local_edges)
            return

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
        if goal_force is not None:
            self.last_goal_force = torch.where(
                refreshed.unsqueeze(-1), goal_force.detach(), self.last_goal_force
            )
        if neigh_index is not None and neigh_mask is not None:
            if self.last_neigh_index is None:
                self.last_neigh_index = neigh_index.detach().clone()
                self.last_neigh_mask = neigh_mask.detach().clone()
            else:
                self.last_neigh_index = torch.where(
                    refreshed.unsqueeze(-1), neigh_index.detach(), self.last_neigh_index
                )
                self.last_neigh_mask = torch.where(
                    refreshed.unsqueeze(-1), neigh_mask.detach(), self.last_neigh_mask
                )
        self.stats.model_calls += 1
        if (
            self.policy in RISK_BUDGET_GLOBAL_FEATURE_POLICIES
            and bool(refreshed.any().item())
        ):
            self.global_last_refresh_step = int(step)
            if self.pending_event_mask is not None:
                self.pending_event_mask.zero_()
        if (
            self.policy in {"paper_sparse", "paper_feature_sparse", "paper_feature_sparse_local", "paper_feature_sparse_local_full_decode"}
            and self.paper_global_refresh_requested
            and bool(refreshed.any().item())
        ):
            if self.global_last_refresh_step is not None:
                self.query_cursor += 1
            self.global_last_refresh_step = int(step)
        self.paper_global_refresh_requested = False
        self.stats.local_source_nodes += int(source_nodes)
        self.stats.local_edges += int(local_edges)

    def paper_refresh_mask(
        self, step: int, active: torch.Tensor
    ) -> tuple[torch.Tensor, bool]:
        """Fast path for the fixed paper query schedule."""
        self.stats.total_steps += 1
        active = active.bool()
        next_interval = self.query_intervals[self.query_cursor % len(self.query_intervals)]
        due = (
            self.global_last_refresh_step is None
            or step - self.global_last_refresh_step >= next_interval
        )
        self.paper_global_refresh_requested = bool(due)
        active_count = int(active.sum().item())
        refreshed = active if due else torch.zeros_like(active)
        refreshed_count = active_count if due else 0
        self.stats.refreshed_targets += refreshed_count
        self.stats.reused_targets += active_count - refreshed_count
        return refreshed, bool(due and active_count > 0)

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
