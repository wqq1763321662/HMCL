"""Assignment, fidelity, stability, and post-hoc metrics for clustering."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def labels_to_onehot(labels: np.ndarray, num_clusters: int | None = None) -> np.ndarray:
    values = np.asarray(labels, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if num_clusters is None:
        num_clusters = int(values.max()) + 1 if values.size else 0
    if num_clusters < 0:
        raise ValueError("num_clusters must be nonnegative")
    if values.size and (values.min() < 0 or values.max() >= num_clusters):
        raise ValueError("labels must be in [0, num_clusters)")
    result = np.zeros((values.size, int(num_clusters)), dtype=np.float32)
    if values.size:
        result[np.arange(values.size), values] = 1.0
    return result


def harden_assignment(S_soft: np.ndarray, repair_empty: bool = True) -> np.ndarray:
    """Deterministically argmax and, when possible, repair empty clusters."""

    soft = np.asarray(S_soft, dtype=np.float32)
    if soft.ndim != 2 or soft.shape[1] < 1:
        raise ValueError("S_soft must have shape [node,cluster]")
    if not np.isfinite(soft).all() or np.any(soft < 0.0):
        raise ValueError("S_soft must contain finite nonnegative values")
    if np.any(soft.sum(axis=1) <= 0.0):
        raise ValueError("every assignment row must have positive mass")
    nodes, clusters = soft.shape
    labels = np.argmax(soft, axis=1).astype(np.int64)
    if repair_empty and clusters <= nodes:
        counts = np.bincount(labels, minlength=clusters)
        for empty in np.flatnonzero(counts == 0):
            donor_clusters = np.flatnonzero(counts > 1)
            if donor_clusters.size == 0:
                break
            candidates = np.flatnonzero(np.isin(labels, donor_clusters))
            confidence = soft[candidates, labels[candidates]]
            donor = int(candidates[np.argmin(confidence)])
            counts[labels[donor]] -= 1
            labels[donor] = int(empty)
            counts[empty] += 1
    return labels_to_onehot(labels, clusters)


def assignment_health(S_soft: np.ndarray) -> dict[str, Any]:
    soft = np.asarray(S_soft, dtype=np.float32)
    if soft.ndim != 2:
        raise ValueError("S_soft must have shape [node,cluster]")
    soft = soft / np.maximum(soft.sum(axis=1, keepdims=True), 1e-8)
    before = np.bincount(np.argmax(soft, axis=1), minlength=soft.shape[1])
    hard = harden_assignment(soft, repair_empty=True)
    sizes = hard.sum(axis=0)
    probabilities = np.clip(soft, 1e-8, 1.0)
    entropy = -np.sum(probabilities * np.log(probabilities), axis=1)
    max_entropy = np.log(max(soft.shape[1], 2))
    expected = soft.shape[0] / soft.shape[1]
    size_cv = float(np.std(sizes) / max(expected, 1e-8))
    empty_before = int(np.sum(before == 0))
    empty_after = int(np.sum(sizes == 0))
    return {
        "cluster_sizes": [int(value) for value in sizes],
        "min_cluster_size": int(sizes.min()) if sizes.size else 0,
        "max_cluster_size": int(sizes.max()) if sizes.size else 0,
        "size_cv": size_cv,
        "empty_cluster_count_before_repair": empty_before,
        "empty_cluster_count": empty_after,
        "repair_applied": bool(empty_before != empty_after),
        "assignment_entropy": float(np.mean(entropy / max_entropy)),
        "effective_cluster_count": float(np.exp(np.mean(entropy))),
        "collapse_penalty": float(empty_after + size_cv),
    }


def _offdiagonal(values: np.ndarray) -> np.ndarray:
    mask = ~np.eye(values.shape[-1], dtype=bool)
    return values[..., mask]


def _project_graph(
    graph: np.ndarray, assignment: np.ndarray, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    gram_inverse = np.linalg.pinv(assignment.T @ assignment, rcond=eps).astype(
        np.float32
    )
    flow = gram_inverse @ assignment.T @ graph @ assignment @ gram_inverse
    reconstruction = assignment @ flow @ assignment.T
    return flow.astype(np.float32), reconstruction.astype(np.float32)


def block_projection_errors(
    graphs: np.ndarray,
    assignment: np.ndarray,
    split_indices: Mapping[str, Sequence[int]],
    *,
    partitions: Sequence[str] = ("train", "validation", "test"),
    eps: float = 1e-8,
) -> dict[str, float | str]:
    """Evaluate named splits without using labels or fitting assignments."""

    graph_array = np.asarray(graphs, dtype=np.float32)
    soft = np.asarray(assignment, dtype=np.float32)
    if graph_array.ndim != 3 or graph_array.shape[-1] != graph_array.shape[-2]:
        raise ValueError("graphs must have shape [sample,node,node]")
    if soft.ndim != 2 or soft.shape[0] != graph_array.shape[1]:
        raise ValueError("assignment must have shape [node,cluster]")
    if graph_array.shape[0] < 1:
        raise ValueError("at least one graph sample is required")
    allowed = {"train", "validation", "test"}
    if set(split_indices) != allowed:
        raise ValueError("split_indices must contain train, validation, and test")
    requested = tuple(str(name) for name in partitions)
    if not requested or any(name not in allowed for name in requested):
        raise ValueError("partitions must contain train, validation, and/or test")
    soft = soft / np.maximum(soft.sum(axis=1, keepdims=True), eps)
    reconstructed = np.stack(
        [_project_graph(graph, soft, eps)[1] for graph in graph_array], axis=0
    )
    error = _offdiagonal(reconstructed - graph_array)
    result: dict[str, float | str] = {"selection_label_usage": "none"}
    for name in requested:
        indices = np.asarray(split_indices[name])
        if (
            indices.ndim != 1
            or indices.size == 0
            or not np.issubdtype(indices.dtype, np.integer)
        ):
            raise ValueError(f"split_indices.{name} must be non-empty integer indices")
        if int(indices.min()) < 0 or int(indices.max()) >= graph_array.shape[0]:
            raise ValueError(f"split_indices.{name} is outside the graph sample range")
        partition_error = error[indices.astype(np.int64)]
        result[f"recon_mse_{name}"] = float(np.mean(partition_error**2))
        result[f"recon_mae_{name}"] = float(np.mean(np.abs(partition_error)))
    return result


def _labels(reference: np.ndarray) -> np.ndarray:
    value = np.asarray(reference)
    if value.ndim == 1:
        return value.astype(np.int64)
    if value.ndim == 2:
        return np.argmax(value, axis=1).astype(np.int64)
    raise ValueError("reference must be labels [N] or assignment [N,K]")


def _pairwise_f1(labels: np.ndarray, reference: np.ndarray) -> float:
    if labels.size < 2:
        return 1.0
    upper = np.triu(np.ones((labels.size, labels.size), dtype=bool), k=1)
    predicted = (labels[:, None] == labels[None, :])[upper]
    truth = (reference[:, None] == reference[None, :])[upper]
    true_positive = float(np.sum(predicted & truth))
    false_positive = float(np.sum(predicted & ~truth))
    false_negative = float(np.sum(~predicted & truth))
    precision = true_positive / max(true_positive + false_positive, 1e-8)
    recall = true_positive / max(true_positive + false_negative, 1e-8)
    return float(2.0 * precision * recall / max(precision + recall, 1e-8))


def _purity(labels: np.ndarray, reference: np.ndarray) -> float:
    correct = 0
    for cluster in np.unique(labels):
        members = reference[labels == cluster]
        if members.size:
            correct += int(np.bincount(members).max())
    return float(correct / max(labels.size, 1))


def posthoc_metrics(labels: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Compute supervised agreement only after clustering is complete."""

    predicted = _labels(labels)
    truth = _labels(reference)
    if predicted.shape != truth.shape:
        raise ValueError("labels and reference must have the same node count")
    return {
        "ari": float(adjusted_rand_score(truth, predicted)),
        "nmi": float(normalized_mutual_info_score(truth, predicted)),
        "pairwise_f1": _pairwise_f1(predicted, truth),
        "purity": _purity(predicted, truth),
    }


def balanced_random_labels(num_nodes: int, num_clusters: int, seed: int) -> np.ndarray:
    if num_clusters < 1 or num_clusters > num_nodes:
        raise ValueError("num_clusters must be in [1, num_nodes]")
    labels = np.arange(num_nodes, dtype=np.int64) % num_clusters
    np.random.default_rng(seed).shuffle(labels)
    return labels


def seed_stability(label_runs: list[np.ndarray]) -> dict[str, float | int]:
    labels = [_labels(run) for run in label_runs]
    if not labels:
        raise ValueError("at least one label run is required")
    if any(run.shape != labels[0].shape for run in labels):
        raise ValueError("all label runs must have the same shape")
    scores = [
        float(adjusted_rand_score(first, second))
        for first, second in combinations(labels, 2)
    ]
    return {
        "pair_count": len(scores),
        "mean_pairwise_ari": float(np.mean(scores)) if scores else 1.0,
        "min_pairwise_ari": float(np.min(scores)) if scores else 1.0,
    }


def json_ready(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(json_ready(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )


__all__ = [
    "labels_to_onehot",
    "harden_assignment",
    "assignment_health",
    "block_projection_errors",
    "posthoc_metrics",
    "balanced_random_labels",
    "seed_stability",
]
