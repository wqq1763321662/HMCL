"""Initialization and loss reductions shared by reported hierarchy workflows."""

from __future__ import annotations
import warnings
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.cluster import KMeans, SpectralClustering
from src.features.netsim import zscore_np
from src.hierarchy.netsim_metrics import labels_to_onehot


def _labels_from_kmeans(X: np.ndarray, K: int, seed: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="KMeans is known to have a memory leak"
        )
        return KMeans(
            n_clusters=K, init="k-means++", n_init=20, random_state=seed
        ).fit_predict(X)


def _labels_from_spectral(
    W: np.ndarray, X: np.ndarray, K: int, seed: int
) -> np.ndarray:
    W = np.maximum(
        (np.asarray(W, dtype=np.float32) + np.asarray(W, dtype=np.float32).T) * 0.5, 0.0
    )
    if float(W.sum()) <= 1e-8:
        return _labels_from_kmeans(X, K, seed)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="KMeans is known to have a memory leak"
        )
        warnings.filterwarnings("ignore", message="Graph is not fully connected")
        return SpectralClustering(
            n_clusters=K,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=seed,
            n_init=20,
        ).fit_predict(W)


def initialize_assignment_logits(
    features: dict[str, np.ndarray],
    K: int,
    seed: int,
    init: str,
    scale: float = 4.0,
    noise: float = 0.01,
    labels: list[int] | np.ndarray | None = None,
) -> np.ndarray:
    X = zscore_np(features["X_node"]).astype(np.float32)
    if labels is not None:
        labels = np.asarray(labels, dtype=np.int64)
        if labels.shape != (X.shape[0],):
            raise ValueError(
                f"init_labels must have shape {(X.shape[0],)}, got {labels.shape}"
            )
        if labels.min(initial=0) < 0 or labels.max(initial=-1) >= K:
            raise ValueError(f"init_labels must be in [0, {K - 1}]")
    elif init == "spectral":
        labels = _labels_from_spectral(features["W_node"], X, K, seed)
    else:
        labels = _labels_from_kmeans(X, K, seed)
    rng = np.random.default_rng(seed)
    return labels_to_onehot(labels, K) * float(scale) + float(noise) * rng.normal(
        size=(X.shape[0], K)
    ).astype(np.float32)


def block_reconstruction_loss(
    G: torch.Tensor, S: torch.Tensor, eps: float = 1e-4
) -> torch.Tensor:
    K = S.shape[1]
    gram = S.T @ S + eps * torch.eye(K, dtype=S.dtype, device=S.device)
    inv = torch.linalg.pinv(gram)
    mid = torch.einsum("kn,tnm,ml->tkl", S.T, G, S)
    F_block = torch.einsum("ab,tbc,cd->tad", inv, mid, inv)
    G_hat = torch.einsum("nk,tkl,ml->tnm", S, F_block, S)
    mask = ~torch.eye(G.shape[1], dtype=torch.bool, device=G.device)
    return (G_hat[:, mask] - G[:, mask]).pow(2).mean()


def spectral_assignment_loss(W: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    W = ((W + W.T) * 0.5).clamp_min(0.0)
    Wn = W / W.max().clamp_min(1e-8)
    coassign = S @ S.T
    pos = (Wn * (1.0 - coassign).pow(2)).sum() / Wn.sum().clamp_min(1e-8)
    neg_mask = 1.0 - Wn
    neg = (neg_mask * coassign.pow(2)).sum() / neg_mask.sum().clamp_min(1e-8)
    return pos + 0.10 * neg


def feature_compactness_loss(X: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    mass = S.sum(dim=0).clamp_min(1e-6)
    centers = (S.T @ X) / mass[:, None]
    recon = S @ centers
    return F.mse_loss(recon, X)


def assignment_health_losses(
    S: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mass = S.sum(dim=0)
    target = torch.full_like(mass, S.shape[0] / S.shape[1])
    balance = ((mass - target) / target.clamp_min(1e-6)).pow(2).mean()
    entropy = -(S.clamp_min(1e-8) * S.clamp_min(1e-8).log()).sum(dim=1).mean()
    gram = S.T @ S
    gram = gram / gram.norm().clamp_min(1e-8)
    eye = torch.eye(S.shape[1], device=S.device, dtype=S.dtype)
    eye = eye / eye.norm().clamp_min(1e-8)
    orth = (gram - eye).pow(2).mean()
    return balance, entropy, orth
