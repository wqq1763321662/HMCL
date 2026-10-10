"""Refine a hierarchy using causal behavior and an optional decaying Power prior."""

from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features.netsim import set_global_seed, zscore_np
from src.hierarchy.netsim_metrics import assignment_health, assignment_labels
from src.hierarchy.reported_objectives import (
    initialize_assignment_logits,
    block_reconstruction_loss,
    spectral_assignment_loss,
    feature_compactness_loss,
    assignment_health_losses,
)


def _device(config: dict[str, Any]) -> torch.device:
    name = str(config.get("device", "cpu"))
    if name == "cuda" and not torch.cuda.is_available():
        name = "cpu"
    return torch.device(name)


def _training_defaults() -> dict[str, Any]:
    defaults = {
        "epochs": 300,
        "lr": 5e-2,
        "weight_decay": 1e-5,
        "batch_t": 128,
        "init": "spectral",
        "lambda_block": 1.0,
        "lambda_spectral": 0.50,
        "lambda_feature": 0.02,
        "lambda_balance": 0.20,
        "lambda_entropy": 0.01,
        "lambda_orth": 0.05,
        "temperature": 1.0,
        "init_logit_scale": 4.0,
        "init_logit_noise": 0.01,
        "init_labels": None,
        "prior_labels": None,
        "lambda_prior": 0.0,
        "prior_epochs": 0,
    }
    return defaults


def learn_power_hierarchy(
    features: dict[str, np.ndarray],
    K: int,
    seed: int,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Optimize assignments; config supplies initial/prior labels and loss weights."""
    set_global_seed(seed)
    cfg = _training_defaults()
    cfg.update(dict(config or {}))
    device = _device(cfg)
    G_all = torch.as_tensor(features["G"], dtype=torch.float32, device=device)
    W = torch.as_tensor(features["W_node"], dtype=torch.float32, device=device)
    X_np = zscore_np(features["X_node"]).astype(np.float32)
    X = torch.as_tensor(X_np, dtype=torch.float32, device=device)
    logits = nn.Parameter(
        torch.as_tensor(
            initialize_assignment_logits(
                features,
                K,
                seed,
                cfg["init"],
                scale=float(cfg["init_logit_scale"]),
                noise=float(cfg["init_logit_noise"]),
                labels=cfg.get("init_labels"),
            ),
            dtype=torch.float32,
            device=device,
        )
    )
    opt = torch.optim.Adam(
        [logits], lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
    )
    epochs = int(cfg["epochs"])
    batch_t = int(cfg["batch_t"])
    rng = np.random.default_rng(seed)
    prior_targets = None
    if cfg.get("prior_labels") is not None:
        prior_labels = np.asarray(cfg["prior_labels"], dtype=np.int64)
        if prior_labels.shape != (X_np.shape[0],):
            raise ValueError(
                f"prior_labels must have shape {(X_np.shape[0],)}, got {prior_labels.shape}"
            )
        if prior_labels.min(initial=0) < 0 or prior_labels.max(initial=-1) >= K:
            raise ValueError(f"prior_labels must be in [0, {K - 1}]")
        prior_targets = torch.as_tensor(prior_labels, dtype=torch.long, device=device)
        if float(cfg["lambda_prior"]) > 0.0 and int(cfg["prior_epochs"]) <= 0:
            raise ValueError(
                "prior_epochs must be positive when lambda_prior is enabled"
            )
    history: list[dict[str, Any]] = []
    requested_snapshots = {
        0,
        epochs,
        *[int(value) for value in cfg.get("snapshot_epochs", [])],
    }
    snapshots: list[dict[str, Any]] = []

    def capture_snapshot(epoch: int) -> None:
        S_snapshot = (
            F.softmax(logits / float(cfg["temperature"]), dim=1).detach().cpu().numpy()
        )
        S_snapshot = S_snapshot / np.maximum(
            S_snapshot.sum(axis=1, keepdims=True), 1e-8
        )
        snapshots.append(
            {
                "epoch": int(epoch),
                "S_soft": S_snapshot.astype(np.float32),
                "labels": assignment_labels(S_snapshot, repair_empty=True),
            }
        )

    capture_snapshot(0)

    for epoch in range(1, epochs + 1):
        if batch_t < G_all.shape[0]:
            idx = torch.as_tensor(
                rng.choice(G_all.shape[0], size=batch_t, replace=False),
                dtype=torch.long,
                device=device,
            )
            G = G_all.index_select(0, idx)
        else:
            G = G_all
        S = F.softmax(logits / float(cfg["temperature"]), dim=1)
        block = (
            block_reconstruction_loss(G, S)
            if float(cfg["lambda_block"]) != 0.0
            else torch.zeros((), dtype=S.dtype, device=S.device)
        )
        spectral = spectral_assignment_loss(W, S)
        feature = (
            feature_compactness_loss(X, S)
            if float(cfg["lambda_feature"]) != 0.0
            else torch.zeros((), dtype=S.dtype, device=S.device)
        )
        balance, entropy, orth = assignment_health_losses(S)
        prior = (
            F.cross_entropy(logits / float(cfg["temperature"]), prior_targets)
            if prior_targets is not None
            else torch.zeros((), dtype=S.dtype, device=S.device)
        )
        prior_weight = (
            float(cfg["lambda_prior"])
            * max(0.0, 1.0 - epoch / int(cfg["prior_epochs"]))
            if prior_targets is not None and int(cfg["prior_epochs"]) > 0
            else 0.0
        )
        loss = (
            float(cfg["lambda_block"]) * block
            + float(cfg["lambda_spectral"]) * spectral
            + float(cfg["lambda_feature"]) * feature
            + float(cfg["lambda_balance"]) * balance
            + float(cfg["lambda_entropy"]) * entropy
            + float(cfg["lambda_orth"]) * orth
            + prior_weight * prior
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([logits], 5.0)
        opt.step()
        if epoch in requested_snapshots:
            capture_snapshot(epoch)
        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 10) == 0:
            h = assignment_health(S.detach().cpu().numpy())
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "block": float(block.detach().cpu()),
                    "spectral": float(spectral.detach().cpu()),
                    "feature": float(feature.detach().cpu()),
                    "balance": float(balance.detach().cpu()),
                    "entropy": float(entropy.detach().cpu()),
                    "orth": float(orth.detach().cpu()),
                    "prior": float(prior.detach().cpu()),
                    "prior_weight": float(prior_weight),
                    "min_size": h["min_cluster_size"],
                    "max_size": h["max_cluster_size"],
                }
            )

    S_np = F.softmax(logits / float(cfg["temperature"]), dim=1).detach().cpu().numpy()
    S_np = S_np / np.maximum(S_np.sum(axis=1, keepdims=True), 1e-8)
    return {
        "method": "power_prior",
        "K": int(K),
        "seed": int(seed),
        "S_soft": S_np.astype(np.float32),
        "labels": assignment_labels(S_np, repair_empty=True),
        "prototypes": None,
        "history": history,
        "snapshots": snapshots,
        "config": cfg,
    }
