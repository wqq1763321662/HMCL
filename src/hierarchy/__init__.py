"""External causal-feature clustering for static hierarchy assignments."""

from .clustering import ClusterResult, fit_clusters
from src.features.causal_behavior import FeaturePackage, build_causal_features
from .selection import run_clustering, select_k_candidate, select_representative_run
from .utils import (
    assignment_health,
    balanced_random_labels,
    block_projection_errors,
    harden_assignment,
    labels_to_onehot,
    posthoc_metrics,
    seed_stability,
)

__all__ = [
    "ClusterResult",
    "FeaturePackage",
    "assignment_health",
    "balanced_random_labels",
    "block_projection_errors",
    "build_causal_features",
    "fit_clusters",
    "harden_assignment",
    "labels_to_onehot",
    "posthoc_metrics",
    "run_clustering",
    "seed_stability",
    "select_k_candidate",
    "select_representative_run",
]
