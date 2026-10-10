"""Named outputs for training and feature export."""

from dataclasses import dataclass, field
from typing import Any
import torch


@dataclass(frozen=True)
class HBCLOutput:
    predictions: torch.Tensor
    raw_graph: torch.Tensor
    message_graph: torch.Tensor
    hierarchy_states: torch.Tensor
    node_states: torch.Tensor
    aux: dict[str, torch.Tensor] = field(default_factory=dict)


@dataclass(frozen=True)
class DifferentiableResult:
    S_soft_raw: torch.Tensor
    S_soft_repaired: torch.Tensor
    S_hard: torch.Tensor
    labels: torch.Tensor
    losses: dict[str, float]
    diagnostics: dict[str, Any]
    history: list[dict[str, float | int]]

    @property
    def S_soft(self):
        return self.S_soft_raw


@dataclass(frozen=True)
class InverseOutput:
    predictions: torch.Tensor
    hierarchy_flow: torch.Tensor
    block_graph: torch.Tensor
    residual_graph: torch.Tensor
    inverse_graph_raw: torch.Tensor
    inverse_graph_message: torch.Tensor
    aux: dict[str, Any]
