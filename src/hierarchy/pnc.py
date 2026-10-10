"""Reported PNC heldout projection and cross-seed scale selection."""

from collections import defaultdict
from typing import Any
import numpy as np
from sklearn.metrics import adjusted_rand_score
from src.features.pnc import _zero_diagonal
from src.hierarchy.netsim_metrics import labels_to_onehot


def projection_fidelity(graphs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    graphs = _zero_diagonal(graphs)
    labels = np.asarray(labels, dtype=np.int64)
    k = int(labels.max()) + 1
    assignment = labels_to_onehot(labels, k).astype(np.float32)
    gram = assignment.T @ assignment + 1e-4 * np.eye(k, dtype=np.float32)
    inverse = np.linalg.pinv(gram).astype(np.float32)
    middle = np.einsum(
        "kn,tnm,ml->tkl", assignment.T, graphs, assignment, optimize=True
    )
    coarse = np.einsum("ab,tbc,cd->tad", inverse, middle, inverse, optimize=True)
    reconstructed = np.einsum(
        "nk,tkl,ml->tnm", assignment, coarse, assignment, optimize=True
    )
    mask = ~np.eye(graphs.shape[1], dtype=bool)
    truth = graphs[:, mask]
    error = reconstructed[:, mask] - truth
    mse = float(np.mean(error**2))
    mae = float(np.mean(np.abs(error)))
    baseline = truth.mean(axis=1, keepdims=True)
    baseline_mse = float(np.mean((truth - baseline) ** 2))
    fidelity = float(1.0 - mse / max(baseline_mse, 1e-12))
    return {
        "heldout_projection_mse": mse,
        "heldout_projection_mae": mae,
        "heldout_baseline_mse": baseline_mse,
        "fidelity": fidelity,
    }


def summarize_candidates(
    rows: list[dict[str, Any]], k_values: list[int]
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["method"]), int(row["K"]))].append(row)
    minimum_k, maximum_k = min(k_values), max(k_values)
    output: list[dict[str, Any]] = []
    for (method, k), items in groups.items():
        pairwise: list[float] = []
        for left in range(len(items)):
            for right in range(left + 1, len(items)):
                pairwise.append(
                    float(
                        adjusted_rand_score(
                            items[left]["labels"], items[right]["labels"]
                        )
                    )
                )
        stability = float(np.mean(pairwise)) if pairwise else 1.0
        fidelity_values = np.asarray(
            [item["fidelity"] for item in items], dtype=np.float64
        )
        size_cv_values = np.asarray(
            [item["size_cv"] for item in items], dtype=np.float64
        )
        fidelity_score = float(np.clip(fidelity_values.mean(), 0.0, 1.0))
        stability_score = float(np.clip(stability, 0.0, 1.0))
        balance_score = float(np.exp(-size_cv_values.mean()))
        parsimony = 0.10 * (k - minimum_k) / max(maximum_k - minimum_k, 1)
        selection_score = float(
            np.cbrt(max(fidelity_score * stability_score * balance_score, 0.0))
            - parsimony
        )
        output.append(
            {
                "method": method,
                "K": k,
                "n_seeds": len(items),
                "fidelity_mean": float(fidelity_values.mean()),
                "fidelity_std": (
                    float(fidelity_values.std(ddof=1)) if len(items) > 1 else 0.0
                ),
                "seed_stability_ari": stability,
                "size_cv_mean": float(size_cv_values.mean()),
                "balance_score": balance_score,
                "parsimony_penalty": parsimony,
                "selection_score": selection_score,
                "selection_uses_rsn_labels": False,
            }
        )
    return sorted(output, key=lambda row: (row["method"], row["K"]))


def select_representative_run(
    rows: list[dict[str, Any]], method: str, k: int
) -> dict[str, Any]:
    candidates = [row for row in rows if row["method"] == method and row["K"] == k]
    if not candidates:
        raise ValueError(f"No runs found for method={method}, K={k}.")
    labels = [np.asarray(row["labels"], dtype=np.int64) for row in candidates]
    if len(candidates) == 1:
        centralities = [1.0]
    else:
        centralities = []
        for index, current in enumerate(labels):
            similarities = [
                adjusted_rand_score(current, other)
                for other_index, other in enumerate(labels)
                if other_index != index
            ]
            centralities.append(float(np.mean(similarities)))
    ranked = sorted(
        zip(candidates, centralities),
        key=lambda item: (item[1], float(item[0]["fidelity"]), -int(item[0]["seed"])),
        reverse=True,
    )
    representative, centrality = ranked[0]
    return {
        **representative,
        "seed_medoid_ari": centrality,
        "representative_selection_uses_rsn_labels": False,
    }
