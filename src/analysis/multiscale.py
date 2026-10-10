"""Reported cross-scale and overlapping-chunk analysis helpers."""

from typing import Iterable
import math
import numpy as np

STABLE = slice(10, 113)


def row_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix)
    return matrix / np.maximum(matrix.sum(axis=-1, keepdims=True), 1e-12)


def off_diagonal(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix)
    mask = ~np.eye(matrix.shape[-1], dtype=bool)
    return matrix[..., mask]


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64).ravel()
    right = np.asarray(right, dtype=np.float64).ravel()
    left = left - left.mean()
    right = right - right.mean()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / denominator) if denominator > 0 else math.nan


def coarsen(graph: np.ndarray, assignment: np.ndarray) -> np.ndarray:
    assignment = np.asarray(assignment, dtype=np.float64)
    occupancy = assignment.sum(axis=0)
    coarse = np.einsum(
        "nk,...nm,ml->...kl", assignment, graph, assignment, optimize=True
    )
    return coarse / np.maximum(occupancy[:, None] * occupancy[None, :], 1e-12)


def recover_macro_from_block(block: np.ndarray, assignment: np.ndarray) -> np.ndarray:
    inverse = np.linalg.pinv(np.asarray(assignment, dtype=np.float64))
    return np.einsum("kn,...nm,ml->...kl", inverse, block, inverse.T, optimize=True)


def aggregate_overlapping_chunks(
    chunks: np.ndarray,
    starts: Iterable[int],
    transitions: int,
) -> np.ndarray:
    chunks = np.asarray(chunks)
    total = np.zeros((transitions, *chunks.shape[2:]), dtype=np.float64)
    counts = np.zeros(transitions, dtype=np.float64)
    for chunk, start in zip(chunks, starts):
        stop = start + chunk.shape[0]
        total[start:stop] += chunk
        counts[start:stop] += 1.0
    if np.any(counts == 0):
        raise ValueError("Chunk starts do not cover every transition")
    return (total / counts.reshape((-1,) + (1,) * (total.ndim - 1))).astype(np.float32)


def summarize_subject_chunks(
    chunks: np.ndarray,
    starts: Iterable[int],
    transitions: int,
    stable: slice = STABLE,
) -> dict[str, np.ndarray | float]:
    chunks = np.asarray(chunks, dtype=np.float32)
    starts = list(starts)
    timeline = aggregate_overlapping_chunks(chunks, starts, transitions)
    timeline_row = row_normalize(timeline)
    local_variances = []
    stable_start = int(stable.start or 0)
    stable_stop = int(stable.stop or transitions)
    for chunk, start in zip(chunks, starts):
        stop = start + chunk.shape[0]
        left = max(start, stable_start) - start
        right = min(stop, stable_stop) - start
        if right - left >= 2:
            local = row_normalize(chunk[left:right])
            local_variances.append(float(off_diagonal(local.var(axis=0)).mean()))
    return {
        "timeline": timeline,
        "timeline_row": timeline_row,
        "stable_mean_raw": timeline[stable].mean(axis=0),
        "stable_mean_row": timeline_row[stable].mean(axis=0),
        "chunk_local_variance": float(np.mean(local_variances)),
    }
