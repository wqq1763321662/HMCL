"""Validation-only clustering selection and test-once evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from sklearn.metrics import silhouette_score

from src.hierarchy.clustering import ClusterResult, fit_clusters
from src.features.causal_behavior import FeaturePackage
from src.hierarchy.utils import (
    assignment_health,
    block_projection_errors,
    posthoc_metrics,
    seed_stability,
    write_json,
)


SELECTION_BASIS = "fidelity_stability_size_only"
SELECTION_FORMULA = (
    "score = fidelity_weight * val_fidelity + stability_weight * "
    "(1 - mean_pairwise_ari) + size_regularity_weight * (1 - size_regularity)"
)
SELECTION_TIE_BREAK = (
    "score,val_fidelity,negative_stability,negative_size_regularity,k,seed"
)
DEFAULT_SELECTION_WEIGHTS = {
    "fidelity": 0.5,
    "stability": 0.3,
    "size_regularity": 0.2,
}


def _method_config(config: Mapping[str, Any], method: str) -> dict[str, Any]:
    method_root = config.get("method_config", config)
    if not isinstance(method_root, Mapping):
        return {}
    common = (
        dict(method_root.get("common", {}))
        if isinstance(method_root.get("common"), Mapping)
        else {}
    )
    methods = method_root.get("methods", {})
    if isinstance(methods, Mapping) and isinstance(methods.get(method), Mapping):
        common.update(methods[method])
    return common


def _split_indices(features: FeaturePackage) -> dict[str, list[int]]:
    value = features.metadata.get("split_indices")
    if not isinstance(value, Mapping):
        raise ValueError("FeaturePackage metadata requires explicit split_indices")
    result = {
        name: [int(index) for index in value[name]]
        for name in ("train", "validation", "test")
        if name in value
    }
    if set(result) != {"train", "validation", "test"}:
        raise ValueError(
            "FeaturePackage split_indices must contain train, validation, and test"
        )
    return result


def _selection_weights(config: Mapping[str, Any]) -> dict[str, float]:
    selection = config.get("selection", {})
    weights_value = (
        selection.get("weights", DEFAULT_SELECTION_WEIGHTS)
        if isinstance(selection, Mapping)
        else DEFAULT_SELECTION_WEIGHTS
    )
    if not isinstance(weights_value, Mapping):
        raise ValueError("selection.weights must be a mapping")
    expected = set(DEFAULT_SELECTION_WEIGHTS)
    if set(weights_value) != expected:
        raise ValueError(
            "selection.weights must contain fidelity, stability, and size_regularity"
        )
    weights = {name: float(weights_value[name]) for name in expected}
    if any(value < 0.0 for value in weights.values()) or not np.isclose(
        sum(weights.values()), 1.0
    ):
        raise ValueError("selection weights must be nonnegative and sum to 1")
    return weights


def _validation_metrics(
    features: FeaturePackage, result: ClusterResult
) -> dict[str, Any]:
    health = assignment_health(result.S_soft_repaired)
    fidelity = block_projection_errors(
        features.graphs,
        result.S_hard,
        _split_indices(features),
        partitions=("train", "validation"),
    )
    labels = result.labels
    same = labels[:, None] == labels[None, :]
    offdiag = ~np.eye(labels.size, dtype=bool)
    affinity = np.asarray(features.W_node, dtype=np.float32)
    within_values = affinity[same & offdiag]
    between_values = affinity[(~same) & offdiag]
    within = float(within_values.mean()) if within_values.size else 0.0
    between = float(between_values.mean()) if between_values.size else 0.0
    size_regularity = float(1.0 / (1.0 + float(health["size_cv"])))
    metrics: dict[str, Any] = {
        **health,
        **fidelity,
        "val_fidelity": float(fidelity["recon_mse_validation"]),
        "size_regularity": size_regularity,
        "affinity_within": within,
        "affinity_between": between,
        "affinity_margin": within - between,
        "label_usage": "none",
        "selection_partition": "validation",
        "test_partition_touched": False,
        "selection_basis": SELECTION_BASIS,
    }
    unique = np.unique(labels)
    if 1 < unique.size < labels.size:
        metrics["silhouette_x_node"] = float(silhouette_score(features.X_node, labels))
    return metrics


def _write_run(
    run_dir: Path,
    result: ClusterResult,
    metrics_unsup: Mapping[str, Any],
    config: Mapping[str, Any],
    reference: np.ndarray | None,
    source_provenance: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / "S_soft_raw.npy", result.S_soft_raw.astype(np.float32))
    np.save(run_dir / "S_soft_repaired.npy", result.S_soft_repaired.astype(np.float32))
    np.save(run_dir / "S_hard.npy", result.S_hard.astype(np.float32))
    np.save(run_dir / "labels.npy", result.labels.astype(np.int64))
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "metrics_unsup.json", metrics_unsup)
    write_json(
        run_dir / "metadata.json",
        {
            "schema_version": 2,
            "method": result.method,
            "num_nodes": int(result.labels.size),
            "num_clusters": int(result.S_soft_repaired.shape[1]),
            "seed": int(config["seed"]),
            "fit_inputs": ["X_node", "W_node"],
            "soft_assignment_raw": "S_soft_raw.npy",
            "soft_assignment_for_downstream": "S_soft_repaired.npy",
            "hard_assignment": "S_hard.npy",
            "supervised_metrics_role": "posthoc_evaluation_only",
            "reference_used_for_fit_or_selection": False,
            "source_provenance": dict(source_provenance or {}),
            "diagnostics": result.diagnostics,
        },
    )
    posthoc_path = run_dir / "metrics_posthoc.json"
    if reference is None:
        if posthoc_path.exists():
            posthoc_path.unlink()
        return None
    metrics = posthoc_metrics(result.labels, reference)
    write_json(posthoc_path, metrics)
    return metrics


def select_representative_run(
    rows: Iterable[Mapping[str, Any]], *, method: str, num_clusters: int
) -> dict[str, Any]:
    """Choose a seed using validation fidelity and size regularity only."""

    candidates = [
        dict(row)
        for row in rows
        if row.get("method") == method
        and int(row.get("num_clusters", -1)) == int(num_clusters)
    ]
    if not candidates:
        raise ValueError("no runs match method and num_clusters")
    required = {"val_fidelity", "size_regularity", "seed"}
    if any(not required.issubset(row) for row in candidates):
        raise ValueError("every seed candidate needs val_fidelity and size_regularity")
    selected = min(
        candidates,
        key=lambda row: (
            float(row["val_fidelity"]),
            -float(row["size_regularity"]),
            int(row["seed"]),
        ),
    )
    selected["selection_basis"] = "validation_only"
    selected["selection_tie_break"] = "val_fidelity,negative_size_regularity,seed"
    return selected


def select_k_candidate(
    candidates: Iterable[Mapping[str, Any]],
    *,
    method: str,
    weights: Mapping[str, float],
) -> dict[str, Any]:
    """Select K deterministically without reading labels or post-hoc metrics."""

    normalized_weights = _selection_weights({"selection": {"weights": weights}})
    scored: list[dict[str, Any]] = []
    required = {
        "num_clusters",
        "representative_seed",
        "val_fidelity",
        "stability",
        "size_regularity",
    }
    for value in candidates:
        if value.get("method") != method:
            continue
        row = {name: value[name] for name in required if name in value}
        if set(row) != required:
            raise ValueError("each K candidate lacks a required unsupervised field")
        fidelity = float(row["val_fidelity"])
        stability = float(row["stability"])
        regularity = float(row["size_regularity"])
        if not all(np.isfinite(item) for item in (fidelity, stability, regularity)):
            raise ValueError("K candidate metrics must be finite")
        score = (
            normalized_weights["fidelity"] * fidelity
            + normalized_weights["stability"] * (1.0 - stability)
            + normalized_weights["size_regularity"] * (1.0 - regularity)
        )
        row.update(
            {
                "method": method,
                "num_clusters": int(row["num_clusters"]),
                "representative_seed": int(row["representative_seed"]),
                "val_fidelity": fidelity,
                "stability": stability,
                "size_regularity": regularity,
                "selection_score": float(score),
            }
        )
        scored.append(row)
    if not scored:
        raise ValueError(f"no K candidates for method {method}")
    selected = min(
        scored,
        key=lambda row: (
            row["selection_score"],
            row["val_fidelity"],
            -row["stability"],
            -row["size_regularity"],
            row["num_clusters"],
            row["representative_seed"],
        ),
    )
    return {
        **selected,
        "selection_basis": SELECTION_BASIS,
        "selection_formula": SELECTION_FORMULA,
        "selection_weights": normalized_weights,
        "tie_break": SELECTION_TIE_BREAK,
        "supervised_label_usage": "none",
    }


def _write_selected_test(
    destination: Path,
    features: FeaturePackage,
    result: ClusterResult,
    selection: Mapping[str, Any],
) -> None:
    selected_dir = destination / "selected" / result.method
    selected_dir.mkdir(parents=True, exist_ok=True)
    np.save(selected_dir / "S_soft_raw.npy", result.S_soft_raw.astype(np.float32))
    np.save(
        selected_dir / "S_soft_repaired.npy",
        result.S_soft_repaired.astype(np.float32),
    )
    np.save(selected_dir / "S_hard.npy", result.S_hard.astype(np.float32))
    np.save(selected_dir / "labels.npy", result.labels.astype(np.int64))
    test_metrics = block_projection_errors(
        features.graphs,
        result.S_hard,
        _split_indices(features),
        partitions=("test",),
    )
    test_metrics.update(
        {
            "evaluation_partition": "test",
            "evaluated_after_selection": True,
            "selection_used_test": False,
            "method": result.method,
            "num_clusters": int(selection["num_clusters"]),
            "seed": int(selection["representative_seed"]),
        }
    )
    write_json(selected_dir / "metrics_test.json", test_metrics)
    write_json(selected_dir / "selection.json", selection)


def run_clustering(
    features: FeaturePackage,
    methods: Iterable[str],
    k_values: Iterable[int],
    seeds: Iterable[int],
    output_dir: str | Path,
    *,
    reference: np.ndarray | None = None,
    config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Fit on train features, select on validation, then evaluate test once."""

    method_list = [str(method) for method in methods]
    k_list = [int(value) for value in k_values]
    seed_list = [int(seed) for seed in seeds]
    if not method_list or not k_list or not seed_list:
        raise ValueError("methods, k_values, and seeds must be non-empty")
    _split_indices(features)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination / "src.features.npz",
        graphs=features.graphs,
        X_graph=features.X_graph,
        X_hidden=features.X_hidden,
        X_node=features.X_node,
    )
    np.save(destination / "affinity.npy", features.W_node.astype(np.float32))
    write_json(destination / "feature_metadata.json", features.metadata)

    options = dict(config or {})
    weights = _selection_weights(options)
    fitted: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for method in method_list:
        for num_clusters in k_list:
            for seed in seed_list:
                method_options = _method_config(options, method)
                result = fit_clusters(
                    method, features, num_clusters, seed, method_options
                )
                metrics_unsup = _validation_metrics(features, result)
                run_dir = destination / method / f"k-{num_clusters}" / f"seed-{seed}"
                fitted.append(
                    {
                        "result": result,
                        "num_clusters": num_clusters,
                        "seed": seed,
                        "metrics": metrics_unsup,
                        "run_dir": run_dir,
                    }
                )
                rows.append(
                    {
                        "method": result.method,
                        "num_clusters": int(num_clusters),
                        "seed": int(seed),
                        "labels": result.labels.copy(),
                        "val_fidelity": float(metrics_unsup["val_fidelity"]),
                        "size_regularity": float(metrics_unsup["size_regularity"]),
                        "run_dir": str(run_dir),
                    }
                )

    candidate_summaries: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    for method in method_list:
        for num_clusters in k_list:
            representative = select_representative_run(
                rows, method=method, num_clusters=num_clusters
            )
            labels = [
                row["labels"]
                for row in rows
                if row["method"] == method and row["num_clusters"] == num_clusters
            ]
            stability = seed_stability(labels)
            candidate_summaries.append(
                {
                    "method": method,
                    "num_clusters": num_clusters,
                    "representative_seed": int(representative["seed"]),
                    "val_fidelity": float(representative["val_fidelity"]),
                    "stability": float(stability["mean_pairwise_ari"]),
                    "stability_diagnostics": stability,
                    "size_regularity": float(representative["size_regularity"]),
                    "selection_partition": "validation",
                }
            )
        selected.append(
            select_k_candidate(candidate_summaries, method=method, weights=weights)
        )

    selection_summary = {
        "schema_version": 2,
        "basis": SELECTION_BASIS,
        "formula": SELECTION_FORMULA,
        "weights": weights,
        "tie_break": SELECTION_TIE_BREAK,
        "selection_partition": "validation",
        "test_used_for_selection": False,
        "supervised_label_usage": "none",
        "candidates": candidate_summaries,
        "selected": selected,
    }
    write_json(destination / "selection_summary.json", selection_summary)

    selected_lookup = {
        (
            row["method"],
            int(row["num_clusters"]),
            int(row["representative_seed"]),
        ): row
        for row in selected
    }
    for item in fitted:
        key = (
            item["result"].method,
            int(item["num_clusters"]),
            int(item["seed"]),
        )
        if key in selected_lookup:
            _write_selected_test(
                destination, features, item["result"], selected_lookup[key]
            )

    # Reference data is deliberately first materialized after fitting and selection.
    reference_array = None if reference is None else np.asarray(reference)
    if (
        reference_array is not None
        and reference_array.shape[0] != features.X_node.shape[0]
    ):
        raise ValueError("reference node count must match FeaturePackage")
    provenance = features.metadata.get("source_provenance")
    for item in fitted:
        result = item["result"]
        run_config = {
            "method": result.method,
            "num_clusters": int(item["num_clusters"]),
            "seed": int(item["seed"]),
            "method_config": _method_config(options, result.method),
            "reference_used_for_fit_or_selection": False,
        }
        metrics_posthoc = _write_run(
            item["run_dir"],
            result,
            item["metrics"],
            run_config,
            reference_array,
            provenance if isinstance(provenance, Mapping) else None,
        )
        if metrics_posthoc is not None:
            for row in rows:
                if (
                    row["method"] == result.method
                    and row["num_clusters"] == item["num_clusters"]
                    and row["seed"] == item["seed"]
                ):
                    row["metrics_posthoc"] = metrics_posthoc
                    break
    return rows


__all__ = ["run_clustering", "select_representative_run", "select_k_candidate"]
