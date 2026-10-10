"""PNC causal profiles and the reported fidelity/stability/parsimony selection."""

import numpy as np
from src.features.netsim import zscore_np, cosine01, normalize01_matrix


def _zero_diagonal(x: np.ndarray) -> np.ndarray:
    output = np.asarray(x, dtype=np.float32).copy()
    index = np.arange(output.shape[-1])
    if output.ndim == 3:
        output[:, index, index] = 0.0
    else:
        output[index, index] = 0.0
    return output


def _profile_features(series: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = _zero_diagonal(series.mean(axis=0))
    std = _zero_diagonal(series.std(axis=0))
    strengths = np.stack(
        [
            mean.sum(axis=1),
            mean.sum(axis=0),
            std.sum(axis=1),
            std.sum(axis=0),
            np.abs(series).mean(axis=(0, 2)),
            np.abs(series).mean(axis=(0, 1)),
        ],
        axis=1,
    ).astype(np.float32)
    features = np.concatenate([mean, mean.T, std, std.T, strengths], axis=1).astype(
        np.float32
    )
    return mean, std, features


def build_rest_feature_package(
    raw_time_first: np.ndarray, row_time_first: np.ndarray
) -> dict[str, np.ndarray]:
    raw = _zero_diagonal(raw_time_first)
    row = _zero_diagonal(row_time_first)
    if raw.shape != row.shape or raw.ndim != 3 or raw.shape[1] != raw.shape[2]:
        raise ValueError(
            f"Expected matching [T,N,N] arrays, got raw={raw.shape}, row={row.shape}."
        )
    raw_mean, raw_std, x_raw = _profile_features(raw)
    row_mean, row_std, x_row = _profile_features(row)
    x_node = zscore_np(
        np.concatenate([zscore_np(x_raw), zscore_np(x_row)], axis=1)
    ).astype(np.float32)
    raw_similarity = cosine01(x_raw)
    row_similarity = cosine01(x_row)
    affinity = normalize01_matrix((raw_mean + raw_mean.T) * 0.5)
    np.fill_diagonal(affinity, 0.0)
    w_node = 0.40 * raw_similarity + 0.35 * row_similarity + 0.25 * affinity
    w_node = np.maximum((w_node + w_node.T) * 0.5, 0.0).astype(np.float32)
    np.fill_diagonal(w_node, 0.0)
    return {
        "G": raw,
        "relative_G": row,
        "hidden": np.zeros((raw.shape[0], raw.shape[1], 1), dtype=np.float32),
        "G_mean": raw_mean,
        "G_std": raw_std,
        "row_mean": row_mean,
        "row_std": row_std,
        "X_graph": x_raw,
        "X_hidden": x_row,
        "X_node": x_node,
        "W_node": w_node,
    }
