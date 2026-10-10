"""Fixed, clustered and differentiable assignments used by formal NetSim runs."""

from pathlib import Path
import numpy as np
import torch
from sklearn.cluster import SpectralClustering
from src.features.netsim import set_global_seed, write_json, zscore_np
from src.hierarchy.reported_objectives import (
    block_reconstruction_loss,
    feature_compactness_loss,
)
from src.hierarchy.reported_clustering import run_method
from src.hierarchy.netsim_metrics import assignment_labels
from src.hierarchy.reported_objectives import (
    initialize_assignment_logits,
    spectral_assignment_loss,
    assignment_health_losses,
)


def fixed_assignment(kind, seed=15):
    if kind == "full":
        return np.eye(50, dtype=np.float32)
    if kind in ("reference", "true"):
        return np.eye(10, dtype=np.float32)[np.arange(50) // 5]
    if kind == "random":
        labels = np.random.default_rng(seed + 938).permutation(
            np.repeat(np.arange(10), 5)
        )
        return np.eye(10, dtype=np.float32)[labels]
    if kind == "k25":
        return np.eye(25, dtype=np.float32)[np.arange(50) // 2]
    raise ValueError(f"Unknown fixed assignment: {kind}")


def discover(
    features,
    method,
    k,
    seed,
    output_dir,
    epochs=160,
    quantile=0.8,
    lag_affinity=None,
    variant="main",
):
    if variant not in {
        "main",
        "no_affinity",
        "no_balance",
        "no_entropy",
        "plus_block",
        "plus_feature",
    }:
        raise ValueError("Unknown differentiable ablation")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_global_seed(seed)
    history = []
    if method == "differentiable":
        w = features["W_node"]
        threshold = float(np.quantile(w[~np.eye(len(w), dtype=bool)], quantile))
        w = np.maximum(w - threshold, 0)
        w /= max(float(w.max()), 1e-8)
        np.fill_diagonal(w, 0)
        # Calibration modifies the loss affinity, not the spectral initializer.
        logits = torch.nn.Parameter(
            torch.tensor(
                initialize_assignment_logits(
                    features, k, seed, "spectral", scale=4.0, noise=0.01
                )
            )
        )
        optimizer = torch.optim.Adam([logits], lr=0.05, weight_decay=1e-5)
        affinity = torch.tensor(w)
        rng = np.random.default_rng(seed)
        for epoch in range(epochs):
            assignment = torch.softmax(logits, 1)
            balance, entropy, orthogonality = assignment_health_losses(assignment)
            loss = (
                0.0 if variant == "no_affinity" else 0.5
            ) * spectral_assignment_loss(affinity, assignment)
            loss = loss + (0.0 if variant == "no_balance" else 0.2) * balance
            loss = (
                loss
                + (0.0 if variant == "no_entropy" else 0.01) * entropy
                + 0.05 * orthogonality
            )
            if variant == "plus_block":
                graphs = torch.tensor(features["G"])
                indices = torch.tensor(
                    rng.choice(len(graphs), min(128, len(graphs)), replace=False)
                )
                loss = loss + 0.25 * block_reconstruction_loss(
                    graphs[indices], assignment
                )
            if variant == "plus_feature":
                loss = loss + 0.02 * feature_compactness_loss(
                    torch.tensor(zscore_np(features["X_node"]).astype(np.float32)),
                    assignment,
                )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([logits], 5)
            optimizer.step()
            history.append(dict(epoch=epoch + 1, loss=float(loss.detach())))
        soft = torch.softmax(logits, 1).detach().numpy()
        labels = assignment_labels(soft, repair_empty=True)
        np.save(out / "loss_affinity.npy", w)
    elif method == "lag_spectral":
        if lag_affinity is None:
            raise ValueError("lag_spectral requires a training-only affinity")
        labels = SpectralClustering(
            k,
            affinity="precomputed",
            assign_labels="kmeans",
            n_init=20,
            random_state=seed,
        ).fit_predict(lag_affinity)
        soft = np.eye(k, dtype=np.float32)[labels]
    else:
        tag = {
            "kmeans": "classical_kmeans",
            "spectral": "classical_spectral",
            "dmon": "dmon",
        }[method]
        result = run_method(
            tag,
            features,
            k,
            seed,
            out,
            config=dict(epochs=epochs, lr=0.02, device="cpu"),
        )
        soft, labels, history = result["S_soft"], result["labels"], result["history"]
    hard = np.eye(k, dtype=np.float32)[labels]
    if not (hard.sum(0) > 0).all():
        raise ValueError("Unoccupied hard cluster")
    np.save(out / "S.npy", hard)
    np.save(out / "S_soft.npy", soft)
    write_json(out / "history.json", history)
    write_json(
        out / "provenance.json",
        dict(
            method=method,
            variant=variant,
            k=k,
            seed=seed,
            truth_used=False,
            assignment_epochs=epochs,
            affinity_quantile=quantile,
            hard_cluster_sizes=hard.sum(0).tolist(),
        ),
    )
    return out / "S.npy"


def lag_affinity(train_data: np.ndarray) -> np.ndarray:
    """Absolute lag-one association, fit only on the normalized training split."""
    x0 = np.asarray(train_data[:-1, :, 0], dtype=np.float64)
    x1 = np.asarray(train_data[1:, :, 0], dtype=np.float64)
    cross = np.corrcoef(x0.T, x1.T)[: x0.shape[1], x0.shape[1] :]
    cross = np.nan_to_num(cross, nan=0.0, posinf=0.0, neginf=0.0)
    affinity = 0.5 * (np.abs(cross) + np.abs(cross.T))
    np.fill_diagonal(affinity, 1.0)
    return affinity.astype(np.float32)
