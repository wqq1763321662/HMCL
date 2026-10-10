"""Graph recovery metrics. Ground truth enters post-hoc evaluation only."""

import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc


def graph_metrics(truth, graph):
    truth, graph = np.asarray(truth), np.asarray(graph)
    if (
        truth.shape != graph.shape
        or graph.ndim != 2
        or graph.shape[0] != graph.shape[1]
    ):
        raise ValueError("truth and graph must be equally sized square matrices")
    mask = ~np.eye(len(graph), dtype=bool)
    precision, recall, _ = precision_recall_curve(truth[mask] != 0, graph[mask])
    return dict(
        roc=float(roc_auc_score(truth[mask] != 0, graph[mask])),
        pr=float(auc(recall, precision)),
        inclusive_roc=float(roc_auc_score((truth != 0).ravel(), graph.ravel())),
    )


def projection_metrics(assignment, block, recovered, effect):
    s = np.asarray(assignment)
    d = s / s.sum(0)
    before, after = d.T @ block @ d, d.T @ recovered @ d
    q = s @ np.linalg.pinv(s)
    return dict(
        macro_corr=float(np.corrcoef(before.ravel(), after.ravel())[0, 1]),
        macro_relative_error=float(
            np.linalg.norm(after - before) / max(np.linalg.norm(before), 1e-12)
        ),
        block_error=float(np.abs(q @ effect @ q).max()),
    )
