"""Subject-level statistics and temporal organization used in PNC analysis."""

import numpy as np
import pandas as pd

# Re-export temporal measures for callers using the combined analysis API.
from src.analysis.temporal import (
    active_edge_metrics,
    group_mean_variance_audit,
    offdiag_mask,
    pooled_top_density_threshold,
    rsn_pair_temporal_variance,
    temporal_modularity_metrics,
)


def hedges_g(child: np.ndarray, adult: np.ndarray) -> float:
    """Bias-corrected standardized adult-minus-child mean difference."""

    child = np.asarray(child, dtype=np.float64)
    adult = np.asarray(adult, dtype=np.float64)
    degrees = child.size + adult.size - 2
    pooled_var = (
        (child.size - 1) * child.var(ddof=1) + (adult.size - 1) * adult.var(ddof=1)
    ) / max(degrees, 1)
    scale = max(abs(float(child.mean())), abs(float(adult.mean())), 1e-30)
    if pooled_var <= 0 or np.sqrt(pooled_var) / scale < 1e-6:
        return float("nan")
    correction = 1.0 - 3.0 / max(4.0 * degrees - 1.0, 1.0)
    return float(correction * (adult.mean() - child.mean()) / np.sqrt(pooled_var))


def compare_groups(
    child: np.ndarray,
    adult: np.ndarray,
    n_perm: int,
    n_boot: int,
    seed: int,
) -> dict[str, float | int]:
    """Permutation test and bootstrap CI with subjects as exchangeable units."""

    child = np.asarray(child, dtype=np.float64)
    adult = np.asarray(adult, dtype=np.float64)
    rng = np.random.default_rng(seed)
    observed = float(adult.mean() - child.mean())
    pooled = np.concatenate([child, adult])
    n_child = child.size
    perm_diffs = np.empty(n_perm, dtype=np.float64)
    for idx in range(n_perm):
        permuted = rng.permutation(pooled)
        perm_diffs[idx] = permuted[n_child:].mean() - permuted[:n_child].mean()
    p_value = float(
        (np.count_nonzero(np.abs(perm_diffs) >= abs(observed)) + 1) / (n_perm + 1)
    )
    boot = np.empty(n_boot, dtype=np.float64)
    for idx in range(n_boot):
        boot_child = child[rng.integers(0, child.size, child.size)]
        boot_adult = adult[rng.integers(0, adult.size, adult.size)]
        boot[idx] = boot_adult.mean() - boot_child.mean()
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
    return {
        "child_mean": float(child.mean()),
        "child_sd": float(child.std(ddof=1)),
        "adult_mean": float(adult.mean()),
        "adult_sd": float(adult.std(ddof=1)),
        "adult_minus_child": observed,
        "bootstrap_ci_low": float(ci_low),
        "bootstrap_ci_high": float(ci_high),
        "permutation_p_two_sided": p_value,
        "hedges_g_adult_minus_child": hedges_g(child, adult),
        "n_child": int(child.size),
        "n_adult": int(adult.size),
        "n_permutations": int(n_perm),
        "n_bootstrap": int(n_boot),
    }


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * p.size / np.arange(1, p.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0.0, 1.0)
    return result


def compare_metric_table(
    child, adult, output_path, n_perm=10000, n_boot=10000, seed=20260908
):
    """Each row is a subject; BH correction spans the supplied metric columns."""
    if list(child.columns) != list(adult.columns):
        raise ValueError("Metric columns must match in order")
    rows = []
    for name in child.columns:
        a = child[name].to_numpy(dtype=float)
        b = adult[name].to_numpy(dtype=float)
        if (
            not np.isfinite(a).all()
            or not np.isfinite(b).all()
            or min(len(a), len(b)) < 2
        ):
            raise ValueError("Each metric needs at least two finite subjects per group")
        rows.append(dict(metric=name, **compare_groups(a, b, n_perm, n_boot, seed)))
    result = pd.DataFrame(rows)
    result["q_bh"] = benjamini_hochberg(result["permutation_p_two_sided"].to_numpy())
    result.to_csv(output_path, index=False)
    return result
