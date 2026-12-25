"""Statistical analysis helpers modeled after lars76/pitch-benchmark.

Provides seeded non-parametric bootstrap 95% confidence intervals, pairwise
two-sided Wilcoxon signed-rank tests with Holm-Bonferroni multiple-comparison
correction, and cross-domain/metric rank-correlation diagnostics.
"""

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr, wilcoxon


def rank_biserial_r(diffs: np.ndarray) -> float:
    """Paired Wilcoxon rank-biserial correlation effect size in [-1, +1]."""
    arr = np.asarray(diffs, dtype=np.float64)
    nz = arr[np.isfinite(arr) & (np.abs(arr) > 1e-12)]
    if len(nz) == 0:
        return 0.0
    ranks = rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    total = w_pos + w_neg
    return float((w_pos - w_neg) / total) if total > 0.0 else 0.0


def clustered_bootstrap_ci(
    clusters: Dict[str, List[float]],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Non-parametric cluster bootstrap 95% CI resampling independent clusters (e.g., source clips/speakers)."""
    cluster_means = []
    for vals in clusters.values():
        clean = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
        if clean:
            cluster_means.append(float(np.mean(clean)))
    if not cluster_means:
        return float("nan"), float("nan"), float("nan")
    arr = np.asarray(cluster_means, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return mean, float(np.quantile(means, alpha / 2.0)), float(np.quantile(means, 1.0 - alpha / 2.0))


def bootstrap_ci(
    values: List[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    arr = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(arr))
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return mean, float(np.quantile(means, alpha / 2.0)), float(np.quantile(means, 1.0 - alpha / 2.0))


def pairwise_significance(
    model_scores: Dict[str, Dict[str, float]],
    alpha: float = 0.05,
    higher_is_better: bool = True,
) -> Dict[str, Dict[str, int]]:
    models = sorted(model_scores.keys())
    tallies = {m: {"beats": 0, "loses": 0, "undetermined": 0} for m in models}
    if len(models) < 2:
        return tallies

    pairs = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m1, m2 = models[i], models[j]
            shared = sorted(set(model_scores[m1].keys()) & set(model_scores[m2].keys()))
            v1 = np.array([model_scores[m1][k] for k in shared], dtype=np.float64)
            v2 = np.array([model_scores[m2][k] for k in shared], dtype=np.float64)
            mask = (~np.isnan(v1)) & (~np.isnan(v2))
            v1, v2 = v1[mask], v2[mask]
            diff = v1 - v2
            nz = diff[np.abs(diff) > 1e-12]
            if len(nz) < 6:
                p_val = 1.0
            else:
                try:
                    _, p_val = wilcoxon(nz, alternative="two-sided")
                    p_val = float(p_val)
                except Exception:
                    p_val = 1.0
            mean_diff = float(np.mean(diff)) if len(diff) > 0 else 0.0
            pairs.append((m1, m2, p_val, mean_diff))

    order = sorted(range(len(pairs)), key=lambda k: pairs[k][2])
    m_tests = len(pairs)
    significant = [False] * m_tests
    for rank, idx in enumerate(order):
        if pairs[idx][2] <= alpha / float(m_tests - rank):
            significant[idx] = True
        else:
            break

    for idx, (m1, m2, _, mean_diff) in enumerate(pairs):
        if not significant[idx] or abs(mean_diff) < 1e-12:
            tallies[m1]["undetermined"] += 1
            tallies[m2]["undetermined"] += 1
        else:
            m1_wins = (mean_diff > 0) if higher_is_better else (mean_diff < 0)
            if m1_wins:
                tallies[m1]["beats"] += 1
                tallies[m2]["loses"] += 1
            else:
                tallies[m2]["beats"] += 1
                tallies[m1]["loses"] += 1
    return tallies


def pairwise_matrix(
    model_scores: Dict[str, Dict[str, float]],
    alpha: float = 0.05,
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    """Return full pairwise Wilcoxon signed-rank stats with Holm-Bonferroni adjusted significance."""
    models = sorted(model_scores.keys())
    pairs: List[Dict[str, Any]] = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m1, m2 = models[i], models[j]
            shared = sorted(set(model_scores[m1].keys()) & set(model_scores[m2].keys()))
            v1 = np.array([model_scores[m1][k] for k in shared], dtype=np.float64)
            v2 = np.array([model_scores[m2][k] for k in shared], dtype=np.float64)
            mask = (~np.isnan(v1)) & (~np.isnan(v2))
            v1, v2 = v1[mask], v2[mask]
            diff = v1 - v2
            nz = diff[np.abs(diff) > 1e-12]
            if len(nz) < 6:
                p_val = 1.0
            else:
                try:
                    _, p_val = wilcoxon(nz, alternative="two-sided")
                    p_val = float(p_val)
                except Exception:
                    p_val = 1.0
            pairs.append({
                "model_a": m1,
                "model_b": m2,
                "n_paired": int(len(diff)),
                "mean_diff": float(np.mean(diff)) if len(diff) > 0 else 0.0,
                "median_diff": float(np.median(diff)) if len(diff) > 0 else 0.0,
                "effect_size_rb": rank_biserial_r(diff),
                "p_raw": p_val,
                "significant": False,
                "winner": "tie",
            })

    order = sorted(range(len(pairs)), key=lambda k: pairs[k]["p_raw"])
    m_tests = len(pairs)
    for rank, idx in enumerate(order):
        if pairs[idx]["p_raw"] <= alpha / float(m_tests - rank):
            pairs[idx]["significant"] = True
            d = pairs[idx]["mean_diff"]
            if abs(d) >= 1e-12:
                a_wins = (d > 0) if higher_is_better else (d < 0)
                pairs[idx]["winner"] = pairs[idx]["model_a"] if a_wins else pairs[idx]["model_b"]
        else:
            break
    return {"models": models, "alpha": alpha, "n_tests": m_tests, "pairs": pairs}


def rank_correlation(
    scores_a: Dict[str, float],
    scores_b: Dict[str, float],
) -> Dict[str, float]:
    """Compute Kendall's tau-b and Spearman's rho between two model rankings over shared models."""
    shared = sorted(
        m for m in (set(scores_a.keys()) & set(scores_b.keys()))
        if not np.isnan(scores_a[m]) and not np.isnan(scores_b[m])
    )
    if len(shared) < 3:
        return {
            "n": len(shared),
            "kendall_tau": float("nan"),
            "kendall_p": float("nan"),
            "spearman_rho": float("nan"),
            "spearman_p": float("nan"),
        }
    a = np.array([scores_a[m] for m in shared], dtype=np.float64)
    b = np.array([scores_b[m] for m in shared], dtype=np.float64)
    kt = kendalltau(a, b)
    sr = spearmanr(a, b)
    return {
        "n": len(shared),
        "kendall_tau": float(kt.statistic),
        "kendall_p": float(kt.pvalue),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
    }
