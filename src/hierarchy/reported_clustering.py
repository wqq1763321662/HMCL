"""Four clustering methods with the reported NetSim/PNC training protocol."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering

from src.features.netsim import set_global_seed
from src.hierarchy.netsim_metrics import (
    assignment_health,
    assignment_labels,
    labels_to_onehot,
)


def _labels_result(
    method: str,
    labels: np.ndarray,
    K: int,
    seed: int,
    config: dict[str, Any] | None = None,
    prototypes: np.ndarray | None = None,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    return {
        "method": method,
        "K": int(K),
        "seed": int(seed),
        "S_soft": labels_to_onehot(labels, int(K)),
        "labels": labels,
        "prototypes": prototypes,
        "history": history or [],
        "config": config or {},
    }


def _soft_result(
    method: str,
    S: np.ndarray,
    K: int,
    seed: int,
    config: dict[str, Any] | None = None,
    prototypes: np.ndarray | None = None,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    S = np.asarray(S, dtype=np.float32)
    S = np.clip(S, 1e-8, None)
    S = S / np.maximum(S.sum(axis=1, keepdims=True), 1e-8)
    return {
        "method": method,
        "K": int(K),
        "seed": int(seed),
        "S_soft": S,
        "labels": assignment_labels(S, repair_empty=True),
        "prototypes": prototypes,
        "history": history or [],
        "config": config or {},
    }


def _kmeans_labels(X: np.ndarray, K: int, seed: int) -> np.ndarray:
    model = KMeans(n_clusters=K, init="k-means++", n_init=20, random_state=seed)
    return model.fit_predict(np.asarray(X, dtype=np.float32))


def _nearest_prototypes(X: np.ndarray, labels: np.ndarray, K: int) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    protos = []
    global_center = X.mean(axis=0)
    for k in range(K):
        idx = np.where(labels == k)[0]
        if idx.size == 0:
            protos.append(global_center)
            continue
        center = X[idx].mean(axis=0)
        nearest = idx[np.argmin(np.linalg.norm(X[idx] - center, axis=1))]
        protos.append(X[nearest])
    return np.stack(protos, axis=0).astype(np.float32)


def _classical_kmeans(
    features: dict[str, np.ndarray], K: int, seed: int
) -> dict[str, Any]:
    X = features["X_node"]
    labels = _kmeans_labels(X, K, seed)
    return _labels_result(
        "classical_kmeans",
        labels,
        K,
        seed,
        prototypes=_nearest_prototypes(X, labels, K),
    )


def _classical_spectral(
    features: dict[str, np.ndarray], K: int, seed: int
) -> dict[str, Any]:
    W = np.asarray(features["W_node"], dtype=np.float32)
    W = np.maximum((W + W.T) * 0.5, 0.0)
    if float(W.sum()) <= 1e-8:
        return _classical_kmeans(features, K, seed)
    model = SpectralClustering(
        n_clusters=K,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=seed,
        n_init=20,
    )
    labels = model.fit_predict(W)
    return _labels_result(
        "classical_spectral",
        labels,
        K,
        seed,
        prototypes=_nearest_prototypes(features["X_node"], labels, K),
    )


def _classical_agglomerative(
    features: dict[str, np.ndarray], K: int, seed: int
) -> dict[str, Any]:
    del seed
    X = np.asarray(features["X_node"], dtype=np.float32)
    try:
        model = AgglomerativeClustering(
            n_clusters=K, metric="euclidean", linkage="ward"
        )
    except TypeError:
        model = AgglomerativeClustering(
            n_clusters=K, affinity="euclidean", linkage="ward"
        )
    labels = model.fit_predict(X)
    return _labels_result(
        "classical_agglomerative",
        labels,
        K,
        0,
        prototypes=_nearest_prototypes(X, labels, K),
    )


def _device(config: dict[str, Any]) -> torch.device:
    name = config.get("device", "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        name = "cpu"
    return torch.device(name)


class SmallEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, K: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, K),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _torch_health(S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mass = S.sum(dim=0)
    target = torch.full_like(mass, S.shape[0] / S.shape[1])
    balance = ((mass - target) / target.clamp_min(1e-6)).pow(2).mean()
    entropy = -(S.clamp_min(1e-8) * S.clamp_min(1e-8).log()).sum(dim=1).mean()
    return balance, entropy


def _orthogonality_loss(S: torch.Tensor) -> torch.Tensor:
    gram = S.T @ S
    gram = gram / gram.norm().clamp_min(1e-8)
    eye = torch.eye(S.shape[1], device=S.device, dtype=S.dtype)
    eye = eye / eye.norm().clamp_min(1e-8)
    return (gram - eye).pow(2).mean()


def _coassignment_loss(S: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    A_hat = S @ S.T
    Wn = W / W.max().clamp_min(1e-8)
    return (A_hat - Wn).pow(2).mean()


def _train_graph_pool(
    features: dict[str, np.ndarray],
    K: int,
    seed: int,
    method: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    set_global_seed(seed)
    device = _device(config)
    X = torch.as_tensor(features["X_node"], dtype=torch.float32, device=device)
    A = torch.as_tensor(features["W_node"], dtype=torch.float32, device=device)
    A = (A + A.T) * 0.5
    A = A.clamp_min(0.0)
    hidden = int(config.get("hidden_dim", max(32, min(128, X.shape[1] * 2))))
    epochs = int(config.get("epochs", 300))
    lr = float(config.get("lr", 2e-2))
    model = SmallEncoder(X.shape[1], hidden, K).to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=float(config.get("weight_decay", 1e-4))
    )
    degree = A.sum(dim=1)
    m2 = degree.sum().clamp_min(1e-8)
    B = A - torch.outer(degree, degree) / m2
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        logits = model(X)
        S = F.softmax(logits, dim=1)
        modularity = torch.trace(S.T @ B @ S) / m2
        main = -modularity
        balance, entropy = _torch_health(S)
        graph_recon = _coassignment_loss(S, A)
        loss = (
            main
            + 0.25 * _orthogonality_loss(S)
            + 0.25 * balance
            + 0.05 * graph_recon
            + 0.01 * entropy
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 10) == 0:
            h = assignment_health(S.detach().cpu().numpy())
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "main": float(main.detach().cpu()),
                    "balance": float(balance.detach().cpu()),
                    "entropy": float(entropy.detach().cpu()),
                    "min_size": h["min_cluster_size"],
                    "max_size": h["max_cluster_size"],
                }
            )
    S_np = F.softmax(model(X), dim=1).detach().cpu().numpy()
    return _soft_result(method, S_np, K, seed, config=config, history=history)


def run_method(
    method_name: str,
    features: dict[str, np.ndarray],
    K: int,
    seed: int,
    out_dir: str | Path,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    del out_dir
    config = dict(config or {})
    set_global_seed(seed)
    if K < 2:
        raise ValueError("K must be >= 2")
    if K > features["X_node"].shape[0]:
        raise ValueError(f"K={K} exceeds N={features['X_node'].shape[0]}")
    if method_name == "classical_kmeans":
        return _classical_kmeans(features, K, seed)
    if method_name == "classical_spectral":
        return _classical_spectral(features, K, seed)
    if method_name == "classical_agglomerative":
        return _classical_agglomerative(features, K, seed)
    if method_name == "dmon":
        return _train_graph_pool(features, K, seed, method_name, config)
    raise ValueError(f"Unknown method: {method_name}")
