from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.features.netsim import ensure_dir, write_json


def as_float(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): as_float(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_float(v) for v in value]
    return value


def labels_to_onehot(labels: np.ndarray, K: int | None = None) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {labels.shape}")
    if K is None:
        K = int(labels.max()) + 1 if labels.size else 0
    out = np.zeros((labels.size, int(K)), dtype=np.float32)
    if labels.size:
        out[np.arange(labels.size), labels] = 1.0
    return out


def harden_assignment(S_soft: np.ndarray, repair_empty: bool = True) -> np.ndarray:
    S = np.asarray(S_soft, dtype=np.float32)
    if S.ndim != 2:
        raise ValueError(f"S_soft must be 2D, got shape {S.shape}")
    N, K = S.shape
    labels = np.argmax(S, axis=1).astype(np.int64)
    if repair_empty and K <= N:
        counts = np.bincount(labels, minlength=K)
        for empty in np.where(counts == 0)[0]:
            donor_clusters = np.where(counts > 1)[0]
            if donor_clusters.size == 0:
                break
            donor_mask = np.isin(labels, donor_clusters)
            donor_indices = np.where(donor_mask)[0]
            current_scores = S[donor_indices, labels[donor_indices]]
            donor = int(donor_indices[np.argmin(current_scores)])
            counts[labels[donor]] -= 1
            labels[donor] = int(empty)
            counts[empty] += 1
    return labels_to_onehot(labels, K)


def assignment_labels(S_soft: np.ndarray, repair_empty: bool = True) -> np.ndarray:
    return np.argmax(
        harden_assignment(S_soft, repair_empty=repair_empty), axis=1
    ).astype(np.int64)


def _offdiag_values(x: np.ndarray) -> np.ndarray:
    if x.ndim == 2:
        mask = ~np.eye(x.shape[0], dtype=bool)
        return x[mask]
    if x.ndim == 3:
        mask = ~np.eye(x.shape[1], dtype=bool)
        return x[:, mask]
    raise ValueError(f"Expected 2D or 3D matrix, got shape {x.shape}")


def _project_one(
    G: np.ndarray, S: np.ndarray, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    K = S.shape[1]
    gram = S.T @ S + eps * np.eye(K, dtype=np.float32)
    inv = np.linalg.pinv(gram).astype(np.float32)
    F = inv @ S.T @ G @ S @ inv
    G_hat = S @ F @ S.T
    return F.astype(np.float32), G_hat.astype(np.float32)


def block_projection_errors(
    G: np.ndarray,
    S: np.ndarray,
    train_fraction: float = 0.8,
    eps: float = 1e-4,
) -> dict[str, float]:
    G = np.asarray(G, dtype=np.float32)
    S = np.asarray(S, dtype=np.float32)
    if G.ndim != 3:
        raise ValueError(f"G must have shape [T,N,N], got {G.shape}")
    if S.ndim != 2 or S.shape[0] != G.shape[1]:
        raise ValueError(
            f"S must have shape [N,K] matching G, got G={G.shape}, S={S.shape}"
        )
    G_hats = []
    for t in range(G.shape[0]):
        _, G_hat = _project_one(G[t], S, eps)
        G_hats.append(G_hat)
    G_hat_all = np.stack(G_hats, axis=0)
    err = _offdiag_values(G_hat_all - G)
    split = max(1, min(G.shape[0] - 1, int(round(G.shape[0] * float(train_fraction)))))
    train_err = _offdiag_values(G_hat_all[:split] - G[:split])
    held_err = _offdiag_values(G_hat_all[split:] - G[split:])
    return {
        "recon_mse_all": float(np.mean(err**2)),
        "recon_mae_all": float(np.mean(np.abs(err))),
        "recon_mse_train": float(np.mean(train_err**2)),
        "recon_mae_train": float(np.mean(np.abs(train_err))),
        "recon_mse_heldout": float(np.mean(held_err**2)),
        "recon_mae_heldout": float(np.mean(np.abs(held_err))),
    }


def assignment_health(S_soft: np.ndarray) -> dict[str, Any]:
    S = np.asarray(S_soft, dtype=np.float32)
    row_sum = np.maximum(S.sum(axis=1, keepdims=True), 1e-8)
    S = S / row_sum
    hard = harden_assignment(S, repair_empty=True)
    sizes = hard.sum(axis=0)
    probs = np.clip(S, 1e-8, 1.0)
    entropy = -np.sum(probs * np.log(probs), axis=1)
    max_entropy = np.log(max(S.shape[1], 2))
    mean_entropy_norm = float(np.mean(entropy / max_entropy))
    expected = S.shape[0] / max(S.shape[1], 1)
    size_cv = float(np.std(sizes) / max(expected, 1e-8))
    empty_count = int(np.sum(sizes <= 0))
    collapse_penalty = float(
        empty_count + size_cv + max(0.0, float(sizes.max()) / max(expected, 1e-8) - 2.0)
    )
    return {
        "cluster_sizes": [float(x) for x in sizes],
        "min_cluster_size": float(sizes.min()) if sizes.size else 0.0,
        "max_cluster_size": float(sizes.max()) if sizes.size else 0.0,
        "size_cv": size_cv,
        "empty_cluster_count": empty_count,
        "assignment_entropy": mean_entropy_norm,
        "effective_cluster_count": float(np.exp(np.mean(entropy))),
        "collapse_penalty": collapse_penalty,
    }


def pairwise_f1(labels: np.ndarray, true_labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    true_labels = np.asarray(true_labels)
    n = labels.size
    if n < 2:
        return 1.0
    pred_same = labels[:, None] == labels[None, :]
    true_same = true_labels[:, None] == true_labels[None, :]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    pred = pred_same[mask]
    truth = true_same[mask]
    tp = float(np.sum(pred & truth))
    fp = float(np.sum(pred & ~truth))
    fn = float(np.sum(~pred & truth))
    precision = tp / max(tp + fp, 1e-8)
    recall = tp / max(tp + fn, 1e-8)
    return float(2 * precision * recall / max(precision + recall, 1e-8))


def purity_score(labels: np.ndarray, true_labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    true_labels = np.asarray(true_labels)
    total = labels.size
    if total == 0:
        return 0.0
    correct = 0
    for cluster in np.unique(labels):
        members = true_labels[labels == cluster]
        if members.size:
            counts = np.bincount(members.astype(np.int64))
            correct += int(counts.max())
    return float(correct / total)


def posthoc_metrics(labels: np.ndarray, true_S: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    true_labels = np.argmax(np.asarray(true_S), axis=1).astype(np.int64)
    return {
        "ari": float(adjusted_rand_score(true_labels, labels)),
        "nmi": float(normalized_mutual_info_score(true_labels, labels)),
        "pairwise_f1": pairwise_f1(labels, true_labels),
        "purity": purity_score(labels, true_labels),
    }


def write_training_log(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    keys: list[str] = []
    for row in history:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in history:
            writer.writerow({key: as_float(row.get(key, "")) for key in keys})


def write_method_artifacts(
    out_dir: str | Path, result: dict[str, Any], metrics: dict[str, Any]
) -> None:
    out_dir = ensure_dir(out_dir)
    S_soft = np.asarray(result["S_soft"], dtype=np.float32)
    S_soft = S_soft / np.maximum(S_soft.sum(axis=1, keepdims=True), 1e-8)
    S_hard = harden_assignment(S_soft, repair_empty=True)
    labels = np.asarray(result.get("labels", np.argmax(S_hard, axis=1)), dtype=np.int64)

    np.save(out_dir / "S_soft.npy", S_soft)
    np.save(out_dir / "S_hard.npy", S_hard.astype(np.float32))
    np.save(out_dir / "labels.npy", labels)
    if result.get("prototypes") is not None:
        np.save(
            out_dir / "prototypes.npy",
            np.asarray(result["prototypes"], dtype=np.float32),
        )

    config = {
        "method": result.get("method"),
        "K": int(result.get("K", S_soft.shape[1])),
        "seed": int(result.get("seed", 0)),
        **dict(result.get("config", {})),
    }
    write_json(out_dir / "config.json", as_float(config))

    metrics_unsup = metrics.get("metrics_unsup", metrics)
    write_json(out_dir / "metrics_unsup.json", as_float(metrics_unsup))
    if "metrics_posthoc" in metrics:
        write_json(
            out_dir / "metrics_posthoc.json", as_float(metrics["metrics_posthoc"])
        )
    write_training_log(out_dir / "training_log.csv", list(result.get("history", [])))
