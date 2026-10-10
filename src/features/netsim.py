"""Exact training-only NetSim causal-behavior descriptors (formal experiment)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: str | Path, payload: dict[str, Any] | list[Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def zscore_np(x: np.ndarray, axis: int = 0, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=axis, keepdims=True)
    std = x.std(axis=axis, keepdims=True)
    return (x - mean) / np.maximum(std, eps)


def _torch_load(path: Path) -> dict[str, torch.Tensor]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_hsl_export(export_dir: str | Path) -> dict[str, torch.Tensor]:
    export_dir = Path(export_dir)
    path = export_dir / "hsl_input.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing HSL export file: {path}")
    data = _torch_load(path)
    required = ["edge_prob_series", "hidden_series"]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"Missing required tensors in {path}: {missing}")
    return data


def tensor_to_np(value: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().float().numpy()
    return np.asarray(value, dtype=np.float32)


def zero_diagonal_matrix(x: np.ndarray) -> np.ndarray:
    y = np.array(x, dtype=np.float32, copy=True)
    if y.ndim == 2:
        np.fill_diagonal(y, 0.0)
    elif y.ndim == 3:
        idx = np.arange(y.shape[-1])
        y[:, idx, idx] = 0.0
    else:
        raise ValueError(f"Expected 2D or 3D matrix, got shape {y.shape}")
    return y


def cosine01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    xn = x / np.maximum(norm, eps)
    sim = xn @ xn.T
    sim = (sim + 1.0) * 0.5
    sim = np.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(sim, 0.0)
    return sim.astype(np.float32)


def normalize01_matrix(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo = float(np.min(x))
    hi = float(np.max(x))
    if hi - lo < eps:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def build_feature_package(
    export_dir: str | Path, cache_dir: str | Path
) -> dict[str, np.ndarray]:
    raw = load_hsl_export(export_dir)
    cache_dir = ensure_dir(cache_dir)

    G = zero_diagonal_matrix(tensor_to_np(raw["edge_prob_series"]))
    relative = zero_diagonal_matrix(
        tensor_to_np(raw.get("relative_edge_series", raw["edge_prob_series"]))
    )
    hidden = tensor_to_np(raw["hidden_series"])

    G_mean = zero_diagonal_matrix(
        tensor_to_np(raw.get("edge_prob_mean", torch.as_tensor(G.mean(axis=0))))
    )
    G_std = zero_diagonal_matrix(G.std(axis=0).astype(np.float32))
    logit_mean = raw.get("logit_adj_mean")
    if logit_mean is None:
        clipped = np.clip(G_mean, 1e-4, 1.0 - 1e-4)
        logit_mean_np = np.log(clipped / (1.0 - clipped)).astype(np.float32)
    else:
        logit_mean_np = zero_diagonal_matrix(tensor_to_np(logit_mean))

    hidden_mean = tensor_to_np(
        raw.get("hidden_mean", torch.as_tensor(hidden.mean(axis=0)))
    )
    hidden_std = tensor_to_np(
        raw.get("hidden_std", torch.as_tensor(hidden.std(axis=0)))
    )

    out_profile = G_mean
    in_profile = G_mean.T
    out_std_profile = G_std
    in_std_profile = G_std.T
    strengths = np.stack(
        [
            G_mean.sum(axis=1),
            G_mean.sum(axis=0),
            G_std.sum(axis=1),
            G_std.sum(axis=0),
            np.abs(relative).mean(axis=(0, 2)),
            np.abs(relative).mean(axis=(0, 1)),
        ],
        axis=1,
    ).astype(np.float32)

    X_graph = np.concatenate(
        [out_profile, in_profile, out_std_profile, in_std_profile, strengths],
        axis=1,
    ).astype(np.float32)
    X_hidden = np.concatenate([hidden_mean, hidden_std], axis=1).astype(np.float32)
    X_node = zscore_np(
        np.concatenate([zscore_np(X_graph), zscore_np(X_hidden)], axis=1)
    )

    graph_sim = cosine01(X_graph)
    hidden_sim = cosine01(X_hidden)
    edge_affinity = normalize01_matrix((G_mean + G_mean.T) * 0.5)
    np.fill_diagonal(edge_affinity, 0.0)
    W_node = 0.45 * graph_sim + 0.25 * hidden_sim + 0.30 * edge_affinity
    W_node = ((W_node + W_node.T) * 0.5).astype(np.float32)
    np.fill_diagonal(W_node, 0.0)

    package: dict[str, np.ndarray] = {
        "G": G.astype(np.float32),
        "relative_G": relative.astype(np.float32),
        "hidden": hidden.astype(np.float32),
        "G_mean": G_mean.astype(np.float32),
        "G_std": G_std.astype(np.float32),
        "logit_mean": logit_mean_np.astype(np.float32),
        "hidden_mean": hidden_mean.astype(np.float32),
        "hidden_std": hidden_std.astype(np.float32),
        "X_graph": X_graph.astype(np.float32),
        "X_hidden": X_hidden.astype(np.float32),
        "X_node": X_node.astype(np.float32),
        "W_node": W_node.astype(np.float32),
    }

    np.savez_compressed(cache_dir / "src.features.npz", **package)
    write_json(
        cache_dir / "features_manifest.json",
        {
            "export_dir": str(Path(export_dir)),
            "num_time": int(G.shape[0]),
            "num_nodes": int(G.shape[1]),
            "feature_dim": int(X_node.shape[1]),
            "similarity_weights": {"graph": 0.45, "hidden": 0.25, "edge": 0.30},
        },
    )
    return package


def load_feature_package(cache_dir: str | Path) -> dict[str, np.ndarray]:
    path = Path(cache_dir) / "src.features.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing feature cache: {path}")
    with np.load(path) as data:
        return {key: data[key] for key in data.files}
