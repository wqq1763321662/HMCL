"""Adapters for the four external clustering methods used in the paper."""

from __future__ import annotations

import random
import warnings
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from torch import nn
from torch.nn import functional as F

from src.features.causal_behavior import FeaturePackage
from src.hierarchy.utils import assignment_health, harden_assignment, labels_to_onehot


SUPPORTED_METHODS = ("kmeans", "agglomerative", "spectral", "dmon")


@contextmanager
def _bounded_loky_cpu_count():
    """Avoid Windows core-probe warnings without import-time environment changes."""

    name = "LOKY_MAX_CPU_COUNT"
    previous = os.environ.get(name)
    os.environ[name] = previous or "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


@dataclass(frozen=True)
class ClusterResult:
    method: str
    labels: np.ndarray
    S_soft_raw: np.ndarray
    S_soft_repaired: np.ndarray
    S_hard: np.ndarray
    diagnostics: dict[str, Any]

    @property
    def S_soft(self) -> np.ndarray:
        """Compatibility alias for the downstream-safe repaired assignment."""

        return self.S_soft_repaired


def _consistent_soft(raw_soft: np.ndarray, hard: np.ndarray) -> np.ndarray:
    """Preserve probabilities unless empty-cluster repair changed the argmax."""

    raw = np.asarray(raw_soft, dtype=np.float32)
    repaired = np.array(raw, copy=True)
    raw_labels = np.argmax(raw, axis=1)
    repaired_labels = np.argmax(hard, axis=1)
    changed = np.flatnonzero(raw_labels != repaired_labels)
    if changed.size:
        repaired[changed] = hard[changed]
    repaired /= np.maximum(repaired.sum(axis=1, keepdims=True), 1e-8)
    return repaired.astype(np.float32)


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _hard_result(
    method: str,
    labels: np.ndarray,
    num_clusters: int,
    seed: int,
    diagnostics: Mapping[str, Any] | None = None,
) -> ClusterResult:
    labels = np.asarray(labels, dtype=np.int64)
    soft_raw = labels_to_onehot(labels, num_clusters)
    hard = harden_assignment(soft_raw, repair_empty=True)
    soft_repaired = _consistent_soft(soft_raw, hard)
    repaired_labels = np.argmax(hard, axis=1).astype(np.int64)
    return ClusterResult(
        method=method,
        labels=repaired_labels,
        S_soft_raw=soft_raw,
        S_soft_repaired=soft_repaired,
        S_hard=hard,
        diagnostics={
            "seed": int(seed),
            "supervised_labels_used": False,
            "assignment_health_raw": assignment_health(soft_raw),
            "assignment_health_repaired": assignment_health(soft_repaired),
            "soft_assignment_for_downstream": "repaired",
            **dict(diagnostics or {}),
        },
    )


def _kmeans(features: FeaturePackage, num_clusters: int, seed: int) -> ClusterResult:
    with _bounded_loky_cpu_count(), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Could not find the number of physical cores.*"
        )
        warnings.filterwarnings(
            "ignore", message="KMeans is known to have a memory leak.*"
        )
        labels = KMeans(
            n_clusters=num_clusters,
            init="k-means++",
            n_init=20,
            random_state=seed,
        ).fit_predict(features.X_node)
    return _hard_result("kmeans", labels, num_clusters, seed)


def _agglomerative(
    features: FeaturePackage, num_clusters: int, seed: int
) -> ClusterResult:
    del seed
    try:
        estimator = AgglomerativeClustering(
            n_clusters=num_clusters, metric="euclidean", linkage="ward"
        )
    except TypeError:
        estimator = AgglomerativeClustering(
            n_clusters=num_clusters, affinity="euclidean", linkage="ward"
        )
    labels = estimator.fit_predict(features.X_node)
    return _hard_result("agglomerative", labels, num_clusters, 0)


def _spectral(features: FeaturePackage, num_clusters: int, seed: int) -> ClusterResult:
    affinity = np.maximum(
        (np.asarray(features.W_node, dtype=np.float32) + features.W_node.T) * 0.5,
        0.0,
    )
    if float(affinity.sum()) <= 1e-8:
        fallback = _kmeans(features, num_clusters, seed)
        return ClusterResult(
            method="spectral",
            labels=fallback.labels,
            S_soft_raw=fallback.S_soft_raw,
            S_soft_repaired=fallback.S_soft_repaired,
            S_hard=fallback.S_hard,
            diagnostics={**fallback.diagnostics, "fallback": "kmeans_zero_affinity"},
        )
    with _bounded_loky_cpu_count(), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Could not find the number of physical cores.*"
        )
        warnings.filterwarnings(
            "ignore", message="KMeans is known to have a memory leak.*"
        )
        labels = SpectralClustering(
            n_clusters=num_clusters,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=seed,
            n_init=20,
        ).fit_predict(affinity)
    return _hard_result("spectral", labels, num_clusters, seed)


class _DMoNEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_clusters: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_clusters),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def _orthogonality_loss(assignment: torch.Tensor) -> torch.Tensor:
    gram = assignment.T @ assignment
    gram = gram / gram.norm().clamp_min(1e-8)
    identity = torch.eye(
        assignment.size(1), device=assignment.device, dtype=assignment.dtype
    )
    identity = identity / identity.norm().clamp_min(1e-8)
    return (gram - identity).square().mean()


def _dmon(
    features: FeaturePackage,
    num_clusters: int,
    seed: int,
    config: Mapping[str, Any],
) -> ClusterResult:
    _set_seed(seed)
    requested_device = str(config.get("device", "cpu"))
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        requested_device = "cpu"
    device = torch.device(requested_device)
    inputs = torch.as_tensor(features.X_node, dtype=torch.float32, device=device)
    affinity = torch.as_tensor(features.W_node, dtype=torch.float32, device=device)
    affinity = ((affinity + affinity.T) * 0.5).clamp_min(0.0)
    hidden_dim = int(config.get("hidden_dim", max(16, min(128, inputs.size(1) * 2))))
    epochs = int(config.get("epochs", 300))
    if epochs < 1:
        raise ValueError("DMoN epochs must be positive")
    encoder = _DMoNEncoder(inputs.size(1), hidden_dim, num_clusters).to(device)
    optimizer = torch.optim.Adam(
        encoder.parameters(),
        lr=float(config.get("lr", 2e-2)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    degree = affinity.sum(dim=1)
    mass = degree.sum().clamp_min(1e-8)
    modularity_matrix = affinity - torch.outer(degree, degree) / mass
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        assignment = F.softmax(encoder(inputs), dim=1)
        modularity = torch.trace(assignment.T @ modularity_matrix @ assignment) / mass
        cluster_mass = assignment.sum(dim=0)
        expected = torch.full_like(cluster_mass, inputs.size(0) / num_clusters)
        balance = ((cluster_mass - expected) / expected.clamp_min(1e-8)).square().mean()
        entropy = (
            -(assignment.clamp_min(1e-8) * assignment.clamp_min(1e-8).log())
            .sum(dim=1)
            .mean()
        )
        target = affinity / affinity.max().clamp_min(1e-8)
        reconstruction = ((assignment @ assignment.T) - target).square().mean()
        loss = (
            -modularity
            + 0.25 * _orthogonality_loss(assignment)
            + 0.25 * balance
            + 0.05 * reconstruction
            + 0.01 * entropy
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 5.0)
        optimizer.step()
        if epoch in {1, epochs} or epoch % max(1, epochs // 10) == 0:
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "modularity": float(modularity.detach().cpu()),
                }
            )
    with torch.no_grad():
        soft = F.softmax(encoder(inputs), dim=1).cpu().numpy().astype(np.float32)
    soft_raw = soft / np.maximum(soft.sum(axis=1, keepdims=True), 1e-8)
    hard = harden_assignment(soft_raw, repair_empty=True)
    soft_repaired = _consistent_soft(soft_raw, hard)
    labels = np.argmax(hard, axis=1).astype(np.int64)
    return ClusterResult(
        method="dmon",
        labels=labels,
        S_soft_raw=soft_raw,
        S_soft_repaired=soft_repaired,
        S_hard=hard,
        diagnostics={
            "seed": int(seed),
            "device": str(device),
            "epochs": epochs,
            "history": history,
            "supervised_labels_used": False,
            "assignment_health_raw": assignment_health(soft_raw),
            "assignment_health_repaired": assignment_health(soft_repaired),
            "soft_assignment_for_downstream": "repaired",
        },
    )


def fit_clusters(
    method: str,
    features: FeaturePackage,
    num_clusters: int,
    seed: int,
    config: Mapping[str, Any] | None = None,
) -> ClusterResult:
    """Fit one external method without accepting labels or reference metrics."""

    normalized_method = str(method).lower()
    if normalized_method not in SUPPORTED_METHODS:
        raise ValueError("supported methods are kmeans, agglomerative, spectral, dmon")
    nodes = int(features.X_node.shape[0])
    if not 2 <= int(num_clusters) <= nodes:
        raise ValueError("num_clusters must be between 2 and the node count")
    if features.W_node.shape != (nodes, nodes):
        raise ValueError("FeaturePackage.W_node must have shape [node,node]")
    if not np.isfinite(features.X_node).all() or not np.isfinite(features.W_node).all():
        raise ValueError("FeaturePackage contains non-finite values")
    options = dict(config or {})
    if normalized_method == "kmeans":
        return _kmeans(features, num_clusters, int(seed))
    if normalized_method == "agglomerative":
        return _agglomerative(features, num_clusters, int(seed))
    if normalized_method == "spectral":
        return _spectral(features, num_clusters, int(seed))
    return _dmon(features, num_clusters, int(seed), options)


__all__ = ["SUPPORTED_METHODS", "ClusterResult", "fit_clusters"]
