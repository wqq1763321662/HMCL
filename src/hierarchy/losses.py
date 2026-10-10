"""Differentiable hierarchy losses with explicit reduction semantics."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def _assignment(value: torch.Tensor) -> torch.Tensor:
    assignment = torch.as_tensor(value)
    if assignment.ndim != 2 or assignment.shape[1] < 1:
        raise ValueError("assignment must have shape [node,cluster]")
    if not torch.is_floating_point(assignment):
        assignment = assignment.to(torch.float32)
    if not torch.isfinite(assignment).all() or torch.any(assignment < 0.0):
        raise ValueError("assignment must contain finite nonnegative values")
    if torch.any(assignment.sum(dim=1) <= 0.0):
        raise ValueError("every assignment row must have positive mass")
    return assignment / assignment.sum(dim=1, keepdim=True).clamp_min(1e-8)


def spectral_smooth_loss(
    affinity: torch.Tensor, assignment: torch.Tensor
) -> torch.Tensor:
    """Formal V2 positive-affinity preservation plus 0.10 negative penalty."""

    soft = _assignment(assignment)
    weights = torch.as_tensor(affinity, dtype=soft.dtype, device=soft.device)
    if weights.shape != (soft.shape[0], soft.shape[0]):
        raise ValueError("affinity must have shape [node,node]")
    if not torch.isfinite(weights).all():
        raise ValueError("affinity must be finite")
    weights = ((weights + weights.T) * 0.5).clamp_min(0.0)
    normalized = weights / weights.max().clamp_min(1e-8)
    coassignment = soft @ soft.T
    positive = (
        normalized * (1.0 - coassignment).square()
    ).sum() / normalized.sum().clamp_min(1e-8)
    negative_mask = 1.0 - normalized
    negative = (
        negative_mask * coassignment.square()
    ).sum() / negative_mask.sum().clamp_min(1e-8)
    return positive + 0.10 * negative


def balance_loss(assignment: torch.Tensor) -> torch.Tensor:
    soft = _assignment(assignment)
    mass = soft.sum(dim=0)
    target = torch.full_like(mass, soft.shape[0] / soft.shape[1])
    return ((mass - target) / target.clamp_min(1e-6)).square().mean()


def entropy_loss(assignment: torch.Tensor) -> torch.Tensor:
    soft = _assignment(assignment)
    probabilities = soft.clamp_min(1e-8)
    return -(probabilities * probabilities.log()).sum(dim=1).mean()


def orthogonality_loss(
    assignment: torch.Tensor, *, behavior_mode: str = "reported_experiment"
) -> torch.Tensor:
    soft = _assignment(assignment)
    gram = soft.T @ soft
    gram = gram / gram.norm().clamp_min(1e-8)
    identity = torch.eye(soft.shape[1], dtype=soft.dtype, device=soft.device)
    identity = identity / identity.norm().clamp_min(1e-8)
    squared = (gram - identity).square()
    if behavior_mode == "reported_experiment":
        return squared.mean()
    if behavior_mode == "paper_equation":
        return squared.sum()
    raise ValueError("behavior_mode must be reported_experiment or paper_equation")


def block_reconstruction_loss(
    graphs: torch.Tensor, assignment: torch.Tensor, eps: float = 1e-4
) -> torch.Tensor:
    soft = _assignment(assignment)
    graph = torch.as_tensor(graphs, dtype=soft.dtype, device=soft.device)
    if graph.ndim != 3 or graph.shape[1:] != (soft.shape[0], soft.shape[0]):
        raise ValueError("graphs must have shape [sample,node,node]")
    if graph.shape[0] < 1 or not torch.isfinite(graph).all():
        raise ValueError("graphs must contain at least one finite sample")
    clusters = soft.shape[1]
    gram = soft.T @ soft + float(eps) * torch.eye(
        clusters, dtype=soft.dtype, device=soft.device
    )
    inverse = torch.linalg.pinv(gram)
    middle = torch.einsum("kn,tnm,ml->tkl", soft.T, graph, soft)
    block = torch.einsum("ab,tbc,cd->tad", inverse, middle, inverse)
    reconstructed = torch.einsum("nk,tkl,ml->tnm", soft, block, soft)
    offdiagonal = ~torch.eye(graph.shape[1], dtype=torch.bool, device=graph.device)
    return (reconstructed[:, offdiagonal] - graph[:, offdiagonal]).square().mean()


def feature_compactness_loss(
    features: torch.Tensor, assignment: torch.Tensor
) -> torch.Tensor:
    soft = _assignment(assignment)
    values = torch.as_tensor(features, dtype=soft.dtype, device=soft.device)
    if values.ndim != 2 or values.shape[0] != soft.shape[0]:
        raise ValueError("features must have shape [node,feature]")
    if not torch.isfinite(values).all():
        raise ValueError("features must be finite")
    mass = soft.sum(dim=0).clamp_min(1e-6)
    centers = (soft.T @ values) / mass[:, None]
    return F.mse_loss(soft @ centers, values)


def finalize_assignment(
    assignment: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, object]]:
    """Validate the selected raw assignment and create an unmodified hard view.

    Empty clusters are a failed training-health condition.  They are never
    silently repaired after validation selection, because such a mutation
    would make the tested assignment differ from the exported one.
    """

    soft = _assignment(assignment).detach().cpu().to(torch.float32)
    labels = torch.argmax(soft, dim=1).to(torch.int64)
    clusters = int(soft.shape[1])
    counts = torch.bincount(labels, minlength=clusters)
    empty = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
    if empty:
        raise ValueError(
            "selected raw assignment collapsed with empty cluster(s): "
            + ", ".join(str(int(index)) for index in empty)
        )
    hard = F.one_hot(labels, num_classes=clusters).to(torch.float32)
    diagnostics: dict[str, object] = {
        "cluster_sizes": [int(value) for value in counts.tolist()],
        "empty_cluster_count": 0,
        "health_gate": "passed_no_empty_clusters",
        "repair_applied": False,
        "soft_assignment_for_validation": "raw",
        "soft_assignment_for_test": "raw",
        "soft_assignment_for_downstream": "raw",
    }
    return soft, hard, labels, diagnostics


__all__ = [
    "spectral_smooth_loss",
    "balance_loss",
    "orthogonality_loss",
    "entropy_loss",
    "block_reconstruction_loss",
    "feature_compactness_loss",
    "finalize_assignment",
]
