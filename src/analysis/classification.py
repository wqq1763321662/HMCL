"""Fold-local repeated classification of exported subject graph representations."""

import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from utils import save_json

N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20260908
METRIC_NAMES = ("accuracy", "balanced_accuracy", "auc", "f1")


def directed_off_diagonal(
    graphs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorize all directed off-diagonal entries in row-major order."""
    graphs = np.asarray(graphs)
    if graphs.ndim != 3 or graphs.shape[1] != graphs.shape[2]:
        raise ValueError(f"expected [subjects,nodes,nodes], got {graphs.shape}")
    n_nodes = graphs.shape[1]
    mask = ~np.eye(n_nodes, dtype=bool)
    source, target = np.nonzero(mask)
    features = graphs[:, mask]
    return features, source.astype(np.int64), target.astype(np.int64)


def metric_values(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if not np.isfinite(y_prob).all():
        raise ValueError("probabilities contain non-finite values")
    y_pred = (y_prob >= 0.5).astype(np.int64)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "auc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred)),
    }


def build_pipeline(n_select: int, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("select", SelectKBest(score_func=f_classif, k=int(n_select))),
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    solver="liblinear",
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=int(seed),
                ),
            ),
        ]
    )


def fit_fold(
    x: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_select: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float], list[str]]:
    """Fit the complete selector/scaler/classifier pipeline on training rows only."""
    pipe = build_pipeline(n_select=n_select, seed=seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(x[train_idx], y[train_idx])
    probability = pipe.predict_proba(x[test_idx])[:, 1].astype(np.float64)
    prediction = pipe.predict(x[test_idx]).astype(np.int64)
    selected = pipe.named_steps["select"].get_support(indices=True).astype(np.int64)
    if selected.size != n_select:
        raise AssertionError(
            f"expected {n_select} selected features, got {selected.size}"
        )
    fold_metrics = metric_values(y[test_idx], probability)
    if not np.array_equal(prediction, (probability >= 0.5).astype(np.int64)):
        raise AssertionError(
            "classifier predictions disagree with 0.5 probability threshold"
        )
    warning_messages = [
        f"{type(item.message).__name__}: {item.message}" for item in caught
    ]
    return prediction, probability, selected, fold_metrics, warning_messages


def bootstrap_metrics(
    y: np.ndarray,
    mean_probability: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[dict[str, dict[str, float]], np.ndarray]:
    """Stratified subject bootstrap of metrics for repeat-averaged probabilities."""
    y = np.asarray(y, dtype=np.int64)
    mean_probability = np.asarray(mean_probability, dtype=np.float64)
    classes = np.unique(y)
    if not np.array_equal(classes, np.array([0, 1], dtype=np.int64)):
        raise ValueError(f"expected binary labels 0/1, got {classes}")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    by_class = [np.flatnonzero(y == label) for label in classes]
    rng = np.random.default_rng(int(seed))
    distribution = np.empty((n_bootstrap, len(METRIC_NAMES)), dtype=np.float64)
    for boot_id in range(n_bootstrap):
        sampled = np.concatenate(
            [
                rng.choice(indices, size=indices.size, replace=True)
                for indices in by_class
            ]
        )
        values = metric_values(y[sampled], mean_probability[sampled])
        distribution[boot_id] = [values[name] for name in METRIC_NAMES]
    intervals = {}
    for metric_id, name in enumerate(METRIC_NAMES):
        lower, upper = np.percentile(distribution[:, metric_id], [2.5, 97.5])
        intervals[name] = {"lower": float(lower), "upper": float(upper)}
    return intervals, distribution


def classify(
    graphs,
    labels,
    output_dir,
    n_select=1000,
    seeds=(15, 25, 35, 45, 55),
    folds=5,
    bootstrap=10000,
):
    """One graph per independent subject; selector/scaler fit inside each fold."""
    x, _, _ = directed_off_diagonal(np.asarray(graphs))
    y = np.asarray(labels, dtype=np.int64)
    if len(y) != len(x) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Provide aligned subject arrays with binary labels 0/1")
    if min(np.bincount(y)) < folds:
        raise ValueError("Each group must contain at least folds subjects")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    n_select = min(int(n_select), x.shape[1])
    predictions = []
    rows = []
    for seed in seeds:
        oof = np.full(len(y), np.nan)
        for fold, (train, test) in enumerate(
            StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y)
        ):
            _, prob, selected, metrics, warnings_seen = fit_fold(
                x, y, train, test, n_select, seed
            )
            oof[test] = prob
            np.savez_compressed(
                output_dir / f"split_{seed}_{fold}.npz",
                train=train,
                test=test,
                selected=selected,
                probability=prob,
            )
            rows.append(dict(seed=seed, fold=fold, **metrics))
        predictions.append(oof)
    predictions = np.asarray(predictions)
    intervals, _ = bootstrap_metrics(y, predictions.mean(0), n_bootstrap=bootstrap)
    pd.DataFrame(rows).to_csv(output_dir / "fold_metrics.csv", index=False)
    repeat_metrics = [
        dict(seed=s, **metric_values(y, p)) for s, p in zip(seeds, predictions)
    ]
    pd.DataFrame(repeat_metrics).to_csv(output_dir / "repeat_metrics.csv", index=False)
    np.savez_compressed(
        output_dir / "predictions.npz", labels=y, probabilities=predictions
    )
    summary = dict(
        repeat_metrics=repeat_metrics,
        bootstrap_intervals=intervals,
        folds=folds,
        n_select=n_select,
        inference_unit="subject",
        upstream_features="Supplied graph representations; cohort-specific model fitting is not redone within classifier folds",
    )
    save_json(summary, output_dir / "summary.json")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graphs", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--n-select", type=int, default=1000)
    args = p.parse_args(argv)
    classify(np.load(args.graphs), np.load(args.labels), args.output_dir, args.n_select)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
