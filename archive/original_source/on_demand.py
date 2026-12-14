"""Scheduling utilities for adaptive STDDN inference refreshes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch


def observation_coverage_bound(
    history_length: int,
    query_intervals: Iterable[int],
    cache_count: int = 2,
) -> int:
    """Return the conservative observed-step bound for cached contexts.

    The bound counts the entry observation as step zero. A query is eligible
    when its history contains only post-entry observations. The returned value
    is one plus the latest age at which ``cache_count`` eligible queries have
    completed over every phase of the periodic query schedule.
    """
    if history_length <= 0:
        raise ValueError("history_length must be positive")
    intervals = tuple(int(v) for v in query_intervals)
    if not intervals or any(v <= 0 for v in intervals):
        raise ValueError("query_intervals must contain positive integers")
    if cache_count <= 0:
        raise ValueError("cache_count must be positive")

    period = sum(intervals)
    offsets = [0]
    for interval in intervals[:-1]:
        offsets.append(offsets[-1] + interval)
    query_times = []
    for cycle in range(3):
        query_times.extend(cycle * period + offset for offset in offsets)

    latest_age = 0
    for entry_phase in range(period):
        eligible = []
        for query_time in query_times:
            if query_time < entry_phase:
                continue
            age = query_time - entry_phase
            if age >= history_length - 1:
                eligible.append(age)
                if len(eligible) == cache_count:
                    latest_age = max(latest_age, age)
                    break
        else:
            raise ValueError("query schedule does not provide enough eligible queries")
    return latest_age + 1


@dataclass
class RefreshStats:
    policy: str
    coverage_bound: int
    total_steps: int = 0
    model_calls: int = 0
    reused_steps: int = 0
    forced_refreshes: int = 0
    threshold_refreshes: int = 0

    def as_dict(self) -> dict[str, float | int | str]:
        ratio = self.model_calls / self.total_steps if self.total_steps else 0.0
        return {
            "policy": self.policy,
            "coverage_bound": self.coverage_bound,
            "total_steps": self.total_steps,
            "model_calls": self.model_calls,
            "reused_steps": self.reused_steps,
            "forced_refreshes": self.forced_refreshes,
            "threshold_refreshes": self.threshold_refreshes,
            "model_call_ratio": ratio,
        }


class RefreshController:
    """Decide when the cached acceleration should be refreshed.

    ``baseline`` refreshes every physical step. ``periodic`` refreshes at a
    fixed interval and after new entries. ``adaptive`` additionally refreshes
    when motion changes exceed the configured thresholds.
    """

    def __init__(
        self,
        policy: str = "baseline",
        refresh_interval: int = 8,
        position_threshold: float = 1.00,
        velocity_threshold: float = 1.50,
        acceleration_threshold: float = 1.50,
        min_refresh_interval: int = 2,
        strict_coverage: bool = False,
        history_length: int = 8,
        query_intervals: Iterable[int] = (8, 8, 9),
        cache_count: int = 2,
    ) -> None:
        if policy not in {"baseline", "periodic", "adaptive"}:
            raise ValueError(f"Unknown refresh policy: {policy}")
        if refresh_interval <= 0 or min_refresh_interval <= 0:
            raise ValueError("refresh intervals must be positive")
        self.policy = policy
        self.refresh_interval = int(refresh_interval)
        self.position_threshold = float(position_threshold)
        self.velocity_threshold = float(velocity_threshold)
        self.acceleration_threshold = float(acceleration_threshold)
        self.min_refresh_interval = int(min_refresh_interval)
        self.strict_coverage = bool(strict_coverage)
        self.coverage_bound = observation_coverage_bound(
            history_length, query_intervals, cache_count
        )

        self.last_refresh_step = -10**9
        self.last_position: torch.Tensor | None = None
        self.last_velocity: torch.Tensor | None = None
        self.last_acceleration: torch.Tensor | None = None
        self.entry_age: torch.Tensor | None = None
        self.stats = RefreshStats(policy=policy, coverage_bound=self.coverage_bound)

    @classmethod
    def from_config(cls, config, device: torch.device | None = None) -> "RefreshController":
        controller = cls(
            policy=getattr(config, "refresh_policy", "baseline"),
            refresh_interval=getattr(config, "refresh_interval", 8),
            position_threshold=getattr(config, "refresh_pos_threshold", 1.00),
            velocity_threshold=getattr(config, "refresh_vel_threshold", 1.50),
            acceleration_threshold=getattr(config, "refresh_acc_threshold", 1.50),
            min_refresh_interval=getattr(config, "refresh_min_interval", 2),
            strict_coverage=getattr(config, "strict_coverage", False),
            history_length=getattr(config, "num_history_feature", 8),
            query_intervals=getattr(config, "query_intervals", (8, 8, 9)),
            cache_count=getattr(config, "cache_count", 2),
        )
        return controller

    def observe(self, step: int, position: torch.Tensor, new_entries: torch.Tensor) -> None:
        """Advance per-slot entry ages for the current physical step."""
        active = torch.isfinite(position).all(dim=-1)
        if self.entry_age is None:
            self.entry_age = torch.full(
                active.shape,
                self.coverage_bound,
                device=position.device,
                dtype=torch.long,
            )
        self.entry_age = torch.where(active, self.entry_age + 1, torch.full_like(self.entry_age, self.coverage_bound))
        new_entries = new_entries.to(dtype=torch.bool, device=position.device) & active
        self.entry_age = torch.where(new_entries, torch.zeros_like(self.entry_age), self.entry_age)
        if step == 0:
            self.entry_age = torch.where(active & ~new_entries, torch.full_like(self.entry_age, self.coverage_bound), self.entry_age)

    def _threshold_triggered(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor,
    ) -> bool:
        if self.last_position is None:
            return True
        active = torch.isfinite(position).all(dim=-1)
        if not bool(active.any().item()):
            return False
        position_delta = torch.linalg.vector_norm(position - self.last_position, dim=-1)
        velocity_delta = torch.linalg.vector_norm(velocity - self.last_velocity, dim=-1)
        acceleration_delta = torch.linalg.vector_norm(acceleration - self.last_acceleration, dim=-1)
        return bool(
            ((position_delta > self.position_threshold) & active).any().item()
            or ((velocity_delta > self.velocity_threshold) & active).any().item()
            or ((acceleration_delta > self.acceleration_threshold) & active).any().item()
        )

    def should_refresh(
        self,
        step: int,
        position: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor,
    ) -> bool:
        self.stats.total_steps += 1
        if self.policy == "baseline":
            return True
        if self.last_position is None:
            return True
        if self.strict_coverage and self.entry_age is not None:
            active = torch.isfinite(position).all(dim=-1)
            if bool(((self.entry_age < self.coverage_bound) & active).any().item()):
                self.stats.forced_refreshes += 1
                return True
        if step - self.last_refresh_step >= self.refresh_interval:
            return True
        if self.policy == "adaptive" and step - self.last_refresh_step >= self.min_refresh_interval:
            if self._threshold_triggered(position, velocity, acceleration):
                self.stats.threshold_refreshes += 1
                return True
        self.stats.reused_steps += 1
        return False

    def record_refresh(
        self,
        step: int,
        position: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor,
    ) -> None:
        if self.last_position is not None and self.entry_age is not None:
            active = torch.isfinite(position).all(dim=-1)
            if bool(((self.entry_age == 0) & active).any().item()):
                self.stats.forced_refreshes += 1
        self.last_refresh_step = int(step)
        self.last_position = position.detach().clone()
        self.last_velocity = velocity.detach().clone()
        self.last_acceleration = acceleration.detach().clone()
        self.stats.model_calls += 1

    def summary(self) -> dict[str, float | int | str]:
        return self.stats.as_dict()

