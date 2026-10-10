"""Canonical causal-feature construction for external clustering.

This module consumes arrays exported by ``HBCL`` but does not import or
load the causal model. Graph inputs are canonical time-major arrays:
``[subject,time,node,node]`` (or ``[time,node,node]`` without subjects).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class FeaturePackage:
    """Node features and affinity with explicit source metadata."""

    graphs: np.ndarray
    X_graph: np.ndarray
    X_hidden: np.ndarray
    X_node: np.ndarray
    W_node: np.ndarray
    metadata: dict[str, Any]


def _canonical_graph(array: np.ndarray, name: str) -> tuple[np.ndarray, str]:
    value = np.asarray(array, dtype=np.float32)
    if value.ndim == 3:
        if value.shape[-1] != value.shape[-2]:
            raise ValueError(f"{name} must use canonical T,N,N or S,T,N,N axes")
        return value[None, ...], "promoted"
    if value.ndim == 4 and value.shape[-1] == value.shape[-2]:
        return value, "provided"
    raise ValueError(f"{name} must use canonical S,T,N,N axes")


def _canonical_hidden(
    array: np.ndarray, subjects: int, times: int, nodes: int
) -> tuple[np.ndarray, str]:
    value = np.asarray(array, dtype=np.float32)
    state = "provided"
    if value.ndim == 3:
        value = value[None, ...]
        state = "promoted"
    if value.ndim != 4 or value.shape[:3] != (subjects, times, nodes):
        raise ValueError(
            "node_states must use canonical S,T,N,D axes aligned with graphs"
        )
    return value, state


def _zero_diagonal(graphs: np.ndarray) -> np.ndarray:
    result = np.array(graphs, dtype=np.float32, copy=True)
    index = np.arange(result.shape[-1])
    result[..., index, index] = 0.0
    return result


def _zscore_columns(
    values: np.ndarray, eps: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float32)
    mean = values.mean(axis=0, keepdims=True)
    scale = values.std(axis=0, keepdims=True)
    normalized = (values - mean) / np.maximum(scale, eps)
    return normalized.astype(np.float32), mean.squeeze(0), scale.squeeze(0)


def _cosine01(values: np.ndarray, eps: float) -> np.ndarray:
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    normalized = values / np.maximum(norm, eps)
    similarity = (normalized @ normalized.T + 1.0) * 0.5
    similarity = np.nan_to_num(similarity, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(similarity, 0.0)
    return similarity.astype(np.float32)


def _normalize01(values: np.ndarray, eps: float) -> np.ndarray:
    lower = float(np.min(values))
    upper = float(np.max(values))
    if upper - lower < eps:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - lower) / (upper - lower)).astype(np.float32)


def _validated_split_indices(
    split_indices: Mapping[str, Sequence[int]], sample_count: int
) -> dict[str, list[int]]:
    required = ("train", "validation", "test")
    if set(split_indices) != set(required):
        raise ValueError(
            "split_indices must contain exactly train, validation, and test"
        )
    normalized: dict[str, list[int]] = {}
    seen: set[int] = set()
    for name in required:
        values = np.asarray(split_indices[name])
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"split_indices.{name} must be a non-empty 1D sequence")
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"split_indices.{name} must contain integer indices")
        indices = [int(value) for value in values]
        if len(set(indices)) != len(indices):
            raise ValueError(f"split_indices.{name} contains duplicate indices")
        if min(indices) < 0 or max(indices) >= sample_count:
            raise ValueError(f"split_indices.{name} is outside the sample range")
        overlap = seen.intersection(indices)
        if overlap:
            raise ValueError(f"split_indices overlap at {sorted(overlap)}")
        seen.update(indices)
        normalized[name] = indices
    expected = set(range(sample_count))
    if seen != expected:
        missing = sorted(expected - seen)
        raise ValueError(
            f"split_indices must partition every sample; missing {missing}"
        )
    return normalized


def _split_sha256(split_indices: Mapping[str, Sequence[int]]) -> str:
    payload = json.dumps(
        {
            name: [int(value) for value in split_indices[name]]
            for name in sorted(split_indices)
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_causal_features(
    raw_graph: np.ndarray,
    message_graph: np.ndarray,
    node_states: np.ndarray,
    *,
    split_indices: Mapping[str, Sequence[int]],
    source_provenance: Mapping[str, Any] | None = None,
    eps: float = 1e-8,
    graph_weight: float = 0.45,
    hidden_weight: float = 0.25,
    edge_weight: float = 0.30,
) -> FeaturePackage:
    """Build paper causal features using only explicitly named training samples.

    Subject and time axes are flattened in subject-major, time-minor order.
    Validation and test samples remain in ``graphs`` for their distinct roles
    but never contribute to feature moments or normalization statistics.
    """

    raw, raw_subject_state = _canonical_graph(raw_graph, "raw_graph")
    message, message_subject_state = _canonical_graph(message_graph, "message_graph")
    if raw.shape != message.shape:
        raise ValueError("raw_graph and message_graph must have identical shapes")
    subjects, times, nodes, _ = raw.shape
    hidden, hidden_subject_state = _canonical_hidden(
        node_states, subjects, times, nodes
    )
    weights = np.asarray([graph_weight, hidden_weight, edge_weight], dtype=np.float64)
    if np.any(weights < 0.0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError(
            "graph, hidden, and edge weights must be nonnegative and sum to 1"
        )

    flat_raw = _zero_diagonal(raw.reshape(-1, nodes, nodes))
    flat_message = _zero_diagonal(message.reshape(-1, nodes, nodes))
    hidden_dim = hidden.shape[-1]
    flat_hidden = hidden.reshape(-1, nodes, hidden_dim).astype(np.float32)
    sample_count = flat_raw.shape[0]
    if sample_count < 3:
        raise ValueError("at least three subject-time samples are required")
    splits = _validated_split_indices(split_indices, sample_count)
    train_index = np.asarray(splits["train"], dtype=np.int64)
    train_raw = flat_raw[train_index]
    train_message = flat_message[train_index]
    train_hidden = flat_hidden[train_index]

    graph_mean = _zero_diagonal(train_raw.mean(axis=0))
    graph_std = _zero_diagonal(train_raw.std(axis=0))
    hidden_mean = train_hidden.mean(axis=0).astype(np.float32)
    hidden_scale = train_hidden.std(axis=0).astype(np.float32)
    strengths = np.stack(
        [
            graph_mean.sum(axis=1),
            graph_mean.sum(axis=0),
            graph_std.sum(axis=1),
            graph_std.sum(axis=0),
            np.abs(train_message).mean(axis=(0, 2)),
            np.abs(train_message).mean(axis=(0, 1)),
        ],
        axis=1,
    ).astype(np.float32)
    X_graph = np.concatenate(
        [graph_mean, graph_mean.T, graph_std, graph_std.T, strengths], axis=1
    ).astype(np.float32)
    X_hidden = np.concatenate([hidden_mean, hidden_scale], axis=1).astype(np.float32)
    graph_scaled, graph_feature_mean, graph_feature_scale = _zscore_columns(
        X_graph, eps
    )
    hidden_scaled, hidden_feature_mean, hidden_feature_scale = _zscore_columns(
        X_hidden, eps
    )
    X_node, node_feature_mean, node_feature_scale = _zscore_columns(
        np.concatenate([graph_scaled, hidden_scaled], axis=1), eps
    )

    graph_similarity = _cosine01(X_graph, eps)
    hidden_similarity = _cosine01(X_hidden, eps)
    edge_affinity = _normalize01((graph_mean + graph_mean.T) * 0.5, eps)
    np.fill_diagonal(edge_affinity, 0.0)
    W_node = (
        graph_weight * graph_similarity
        + hidden_weight * hidden_similarity
        + edge_weight * edge_affinity
    )
    W_node = np.maximum((W_node + W_node.T) * 0.5, 0.0).astype(np.float32)
    np.fill_diagonal(W_node, 0.0)

    metadata: dict[str, Any] = {
        "schema_version": 2,
        "axis_order": {
            "raw_graph": "S,T,N,N",
            "message_graph": "S,T,N,N",
            "node_states": "S,T,N,D",
            "graphs_flattened": "sample,N,N",
        },
        "input_subject_axis": raw_subject_state,
        "message_subject_axis": message_subject_state,
        "hidden_subject_axis": hidden_subject_state,
        "subjects": int(subjects),
        "times_per_subject": int(times),
        "num_nodes": int(nodes),
        "hidden_dim": int(hidden_dim),
        "sample_count": int(sample_count),
        "train_sample_count": len(splits["train"]),
        "validation_sample_count": len(splits["validation"]),
        "test_sample_count": len(splits["test"]),
        "split_indices": splits,
        "split_indices_sha256": _split_sha256(splits),
        "sample_index_semantics": "flattened_subject_major_time_minor",
        "normalization_fit": "train_only",
        "feature_sources": {
            "X_graph": "raw_graph_mean_std_direction_strength + message_strength",
            "X_hidden": "node_states_mean_std",
            "X_node": "zscore(concat(zscore(X_graph),zscore(X_hidden)))",
            "W_node": "weighted_graph_hidden_edge_affinity",
        },
        "feature_block_sizes": {
            "X_graph": int(X_graph.shape[1]),
            "X_hidden": int(X_hidden.shape[1]),
        },
        "similarity_weights": {
            "graph": float(graph_weight),
            "hidden": float(hidden_weight),
            "edge": float(edge_weight),
        },
        "normalization": {
            "hidden_mean": hidden_mean.tolist(),
            "hidden_scale": hidden_scale.tolist(),
            "graph_feature_mean": graph_feature_mean.tolist(),
            "graph_feature_scale": graph_feature_scale.tolist(),
            "hidden_feature_mean": hidden_feature_mean.tolist(),
            "hidden_feature_scale": hidden_feature_scale.tolist(),
            "node_feature_mean": node_feature_mean.tolist(),
            "node_feature_scale": node_feature_scale.tolist(),
        },
    }
    if source_provenance is not None:
        metadata["source_provenance"] = dict(source_provenance)
    return FeaturePackage(
        graphs=flat_raw.astype(np.float32),
        X_graph=X_graph,
        X_hidden=X_hidden,
        X_node=X_node,
        W_node=W_node,
        metadata=metadata,
    )


__all__ = ["FeaturePackage", "build_causal_features"]
