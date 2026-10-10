"""Reported descriptive cohort separation (not classification or inference)."""

import math
import numpy as np


def group_separation_metrics(child: np.ndarray, adult: np.ndarray) -> dict[str, float]:
    child = np.asarray(child, dtype=np.float64).ravel()
    adult = np.asarray(adult, dtype=np.float64).ravel()
    data_range = max(float(child.max()), float(adult.max())) - min(
        float(child.min()), float(adult.min())
    )
    data_range = data_range if data_range > 1e-12 else 1.0
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    child_mean, adult_mean = child.mean(), adult.mean()
    child_var, adult_var = child.var(), adult.var()
    covariance = ((child - child_mean) * (adult - adult_mean)).mean()
    ssim = ((2 * child_mean * adult_mean + c1) * (2 * covariance + c2)) / (
        (child_mean**2 + adult_mean**2 + c1) * (child_var + adult_var + c2)
    )
    cosine = child @ adult / max(np.linalg.norm(child) * np.linalg.norm(adult), 1e-12)
    p, q = np.clip(child, 0.0, None), np.clip(adult, 0.0, None)
    p, q = p / max(p.sum(), 1e-12), q / max(q.sum(), 1e-12)
    midpoint = 0.5 * (p + q)
    p_mask, q_mask = p > 0, q > 0
    jsd = 0.5 * np.sum(p[p_mask] * np.log2(p[p_mask] / midpoint[p_mask]))
    jsd += 0.5 * np.sum(q[q_mask] * np.log2(q[q_mask] / midpoint[q_mask]))
    return {
        "ssim": float(ssim),
        "cosine": float(cosine),
        "jsd": float(jsd),
        "normalized_sed": float(np.linalg.norm(child - adult) / math.sqrt(child.size)),
    }
