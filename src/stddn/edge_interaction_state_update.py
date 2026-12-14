"""Edge-aware learned dynamics for cached pedestrian interaction states."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn


class EdgeInteractionStateUpdater(nn.Module):
    """Predict an edge-conditioned interaction-state transition and its risk."""

    checkpoint_type = "edge_interaction_state_v3_risk"

    def __init__(
        self,
        interaction_dim: int,
        self_feature_dim: int,
        ped_feature_dim: int = 6,
        hidden_dim: int = 96,
        max_delta_norm: float = 0.5,
        risk_delta_threshold: float = 0.08,
    ) -> None:
        super().__init__()
        self.interaction_dim = int(interaction_dim)
        self.self_feature_dim = int(self_feature_dim)
        self.ped_feature_dim = int(ped_feature_dim)
        self.max_delta_norm = float(max_delta_norm)
        self.risk_delta_threshold = float(risk_delta_threshold)

        edge_input_dim = 2 * interaction_dim + self_feature_dim + ped_feature_dim + 1
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.edge_message = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, interaction_dim),
        )
        self.edge_score = nn.Linear(hidden_dim, 1)
        node_input_dim = interaction_dim + self_feature_dim + hidden_dim + 1
        self.node_encoder = nn.Sequential(
            nn.Linear(node_input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.delta_head = nn.Linear(hidden_dim, interaction_dim)
        self.risk_head = nn.Linear(hidden_dim, 1)
        self.update_gate = nn.Linear(hidden_dim, 1)

    @staticmethod
    def _finite(value: torch.Tensor) -> torch.Tensor:
        return torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)

    def forward(
        self,
        cached_interaction: torch.Tensor,
        self_features: torch.Tensor,
        ped_features: torch.Tensor,
        neigh_mask: torch.Tensor,
        neighbor_interaction: torch.Tensor,
        age: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cached_interaction = self._finite(cached_interaction)
        self_features = self._finite(self_features)
        ped_features = self._finite(ped_features)
        neighbor_interaction = self._finite(neighbor_interaction)
        age = self._finite(age.to(dtype=cached_interaction.dtype))
        if age.ndim == cached_interaction.ndim - 1:
            age = age.unsqueeze(-1)

        target = cached_interaction.unsqueeze(-2).expand_as(neighbor_interaction)
        node_features = self_features.unsqueeze(-2).expand(
            *neighbor_interaction.shape[:-1], self_features.shape[-1]
        )
        edge_age = age.unsqueeze(-2).expand(*neighbor_interaction.shape[:-1], 1)
        edge_input = torch.cat(
            (target, neighbor_interaction, node_features, ped_features, edge_age),
            dim=-1,
        )
        edge_hidden = self.edge_encoder(edge_input)
        mask = neigh_mask.bool()
        masked_hidden = edge_hidden * mask.unsqueeze(-1).to(edge_hidden.dtype)

        logits = self.edge_score(edge_hidden).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e4)
        attention = torch.softmax(logits, dim=-1)
        attention = attention * mask.to(attention.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        pooled_edge = (masked_hidden * attention.unsqueeze(-1)).sum(dim=-2)
        pooled_edge = torch.nan_to_num(pooled_edge, nan=0.0, posinf=0.0, neginf=0.0)

        node_input = torch.cat((cached_interaction, self_features, pooled_edge, age), dim=-1)
        node_hidden = self.node_encoder(node_input)
        raw_delta = self.delta_head(node_hidden)
        raw_norm = raw_delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = torch.clamp(self.max_delta_norm / raw_norm, max=1.0)
        residual = raw_delta * scale
        gate = torch.sigmoid(self.update_gate(node_hidden))
        delta = gate * residual
        risk = torch.sigmoid(self.risk_head(node_hidden))
        updated = cached_interaction + delta
        return updated, delta, risk

    def config(self) -> Dict[str, int | float | str]:
        return {
            "type": self.checkpoint_type,
            "interaction_dim": self.interaction_dim,
            "self_feature_dim": self.self_feature_dim,
            "ped_feature_dim": self.ped_feature_dim,
            "hidden_dim": self.edge_encoder[0].out_features,
            "max_delta_norm": self.max_delta_norm,
            "risk_delta_threshold": self.risk_delta_threshold,
        }

    def save_checkpoint(
        self,
        path: str | Path,
        optimizer: Optional[torch.optim.Optimizer] = None,
        epoch: Optional[int] = None,
        metrics: Optional[Dict[str, object]] = None,
    ) -> None:
        payload = {
            "model_state_dict": self.state_dict(),
            "config": self.config(),
            "epoch": epoch,
            "metrics": metrics or {},
        }
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        torch.save(payload, str(path))

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: torch.device | str = "cpu",
    ) -> "EdgeInteractionStateUpdater":
        payload = torch.load(str(path), map_location=device)
        config = dict(payload["config"])
        config.pop("type", None)
        model = cls(**config)
        model.load_state_dict(payload["model_state_dict"])
        return model.to(device)


def edge_state_loss(
    predicted_delta: torch.Tensor,
    predicted_risk: torch.Tensor,
    target_delta: torch.Tensor,
    risk_delta_threshold: float,
) -> torch.Tensor:
    """Jointly fit state transitions and the event that exceeds the error budget."""
    delta_loss = F.smooth_l1_loss(predicted_delta, target_delta)
    target_risk = (target_delta.norm(dim=-1, keepdim=True) > risk_delta_threshold).to(
        dtype=predicted_risk.dtype
    )
    risk_loss = F.binary_cross_entropy(predicted_risk, target_risk)
    return delta_loss + 0.25 * risk_loss