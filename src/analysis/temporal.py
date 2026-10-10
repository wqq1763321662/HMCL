"""Reported temporal metrics; subject input axes are [node,node,time]."""

import math
import numpy as np


def offdiag_mask(n: int) -> np.ndarray:
    return ~np.eye(n, dtype=bool)


def pooled_top_density_threshold(
    child_group_mean: np.ndarray,
    adult_group_mean: np.ndarray,
    density: float,
) -> tuple[float, int]:
    """Threshold pooled group-mean off-diagonal edges at a fixed density.

    The threshold is label symmetric: both group means contribute equally and
    diagonal self-connections are excluded.  Ties may yield slightly more than
    ``top_k`` active entries in downstream subject graphs.
    """

    child = np.asarray(child_group_mean, dtype=np.float64)
    adult = np.asarray(adult_group_mean, dtype=np.float64)
    if (
        child.shape != adult.shape
        or child.ndim != 2
        or child.shape[0] != child.shape[1]
    ):
        raise ValueError("Expected two square group-mean matrices with identical shape")
    if not 0.0 < density <= 1.0:
        raise ValueError("density must lie in (0, 1]")
    mask = offdiag_mask(child.shape[0])
    pooled = np.concatenate([child[mask], adult[mask]])
    top_k = min(pooled.size, max(1, int(math.ceil(pooled.size * density))))
    threshold = float(np.partition(pooled, -top_k)[-top_k])
    return threshold, top_k


def active_edge_metrics(subject_time: np.ndarray, threshold: float) -> dict[str, float]:
    """Summarize active directed edges for one subject using a fixed threshold."""

    arr = np.asarray(subject_time, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1]:
        raise ValueError("subject_time must have shape [node, node, time]")
    mask = offdiag_mask(arr.shape[0])
    active = (arr >= threshold) & mask[:, :, None]
    edge_time_total = int(mask.sum() * arr.shape[2])
    stable_mean_active = (arr.mean(axis=2) >= threshold) & mask
    return {
        "active_edge_time_count": int(active.sum()),
        "active_edge_time_fraction": float(active.sum() / edge_time_total),
        "unique_active_edge_count": int(active.any(axis=2).sum()),
        "stable_mean_active_edge_count": int(stable_mean_active.sum()),
    }


def group_mean_variance_audit(
    graph_time: np.ndarray, stable_idx: np.ndarray
) -> dict[str, float]:
    """Contrast all-transition and stable-period edge variance for a group mean."""

    arr = np.asarray(graph_time, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1]:
        raise ValueError("graph_time must have shape [node, node, time]")
    stable_idx = np.asarray(stable_idx, dtype=int)
    off = offdiag_mask(arr.shape[0])
    all_variance = np.var(arr, axis=2, ddof=1)
    stable_variance = np.var(arr[..., stable_idx], axis=2, ddof=1)
    return {
        "all_transition_mean_edge_variance": float(all_variance[off].mean()),
        "stable_mean_edge_variance": float(stable_variance[off].mean()),
        "all_to_stable_ratio": float(
            all_variance[off].mean() / max(stable_variance[off].mean(), 1e-30)
        ),
    }


def rsn_pair_temporal_variance(
    edge_variance: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    """Mean edge variance for every directed RSN pair, excluding ROI self-edges."""

    variance = np.asarray(edge_variance, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    if variance.shape != (labels.size, labels.size):
        raise ValueError("edge_variance and labels have incompatible shapes")
    k = int(labels.max()) + 1
    pair = np.zeros((k, k), dtype=np.float64)
    off = offdiag_mask(labels.size)
    for src in range(k):
        for dst in range(k):
            mask = (labels[:, None] == src) & (labels[None, :] == dst) & off
            pair[src, dst] = float(variance[mask].mean()) if mask.any() else 0.0
    return pair


def temporal_modularity_metrics(
    subject_time: np.ndarray, labels: np.ndarray
) -> dict[str, float]:
    """Summarize edge-wise temporal fluctuation and its RSN organization."""

    arr = np.asarray(subject_time, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    if arr.ndim != 3 or arr.shape[:2] != (labels.size, labels.size):
        raise ValueError("subject_time must be [node, node, time] and match labels")
    variance = np.var(arr, axis=2, ddof=1)
    off = offdiag_mask(labels.size)
    within = (labels[:, None] == labels[None, :]) & off
    between = (labels[:, None] != labels[None, :]) & off
    within_mean = float(variance[within].mean())
    between_mean = float(variance[between].mean())
    total_mass = float(variance[off].sum())
    within_mass = float(variance[within].sum())
    pair = rsn_pair_temporal_variance(variance, labels)
    pair_mass = pair.ravel()
    pair_total = float(pair_mass.sum())
    if pair_total > 0:
        prob = pair_mass / pair_total
        positive = prob > 0
        hhi = float(np.square(prob).sum())
        entropy = float(-(prob[positive] * np.log(prob[positive])).sum())
        entropy_concentration = float(1.0 - entropy / np.log(prob.size))
        top5_share = float(np.sort(prob)[-min(5, prob.size) :].sum())
    else:
        hhi = entropy_concentration = top5_share = 0.0
    return {
        "mean_temporal_variance": float(variance[off].mean()),
        "within_mean_temporal_variance": within_mean,
        "between_mean_temporal_variance": between_mean,
        "within_between_variance_ratio": float(within_mean / max(between_mean, 1e-30)),
        "within_variance_mass_share": float(within_mass / max(total_mass, 1e-30)),
        "rsn_pair_concentration_hhi": hhi,
        "rsn_pair_entropy_concentration": entropy_concentration,
        "rsn_pair_top5_share": top5_share,
    }
