"""
Metrics, bootstrap confidence intervals, and paired AUC significance testing.

Replaces the bootstrap in ``test.py``, which had four defects:

1. **It re-ran full model inference on every one of the 1000 iterations.** The
   model is deterministic at eval time, so resampling patients and re-predicting
   yields exactly the predictions already computed. This multiplied evaluation
   cost by 1000 for no statistical benefit.

2. **No seed.** ``np.random.choice`` was called unseeded, so the published
   confidence intervals cannot be regenerated.

3. **Degenerate resamples were silently absorbed.** ``calculate_metrics``
   returns ``None`` for ROC/PR AUC when a resample happens to contain a single
   class. Those ``None`` values were written straight into the results frame,
   and ``pandas`` then dropped them from column means -- so the reported AUC was
   an average over an unknown, label-dependent subset of iterations. Resampling
   is now stratified by outcome, which cannot produce a single-class draw.

4. **No interval was ever computed.** The script wrote raw per-iteration rows;
   percentile and bias-corrected accelerated (BCa) intervals are computed here.

Also adds DeLong's test, so "our model beats the baseline" can be stated with a
p-value on the same patients rather than by comparing two intervals by eye.
"""

from typing import Dict, Optional, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    roc_auc_score,
    roc_curve,
)

DEFAULT_BOOTSTRAP = 2000
DEFAULT_SEED = 42

# The five simultaneous targets requested for this revision.
DEFAULT_TARGETS = {
    "roc_auc": 0.80,
    "accuracy": 0.70,
    "precision": 0.60,
    "recall": 0.86,
    "f1": 0.70,
}

# The image-only maskoh goal: a *balanced* operating point (recall and precision
# both cleared at the same threshold), which is stricter on precision and looser
# on recall than DEFAULT_TARGETS. Kept separate so changing the maskoh goal does
# not perturb the main revision grid, which still ranks against DEFAULT_TARGETS.
MASKOH_TARGETS = {
    "roc_auc": 0.80,
    "accuracy": 0.70,
    "precision": 0.70,
    "recall": 0.80,
    "f1": 0.70,
}


def target_score(metrics: Dict[str, float], targets: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """
    Rank one set of point-estimate metrics against the study's target thresholds.

    ``metrics`` is a plain {name: value} dict -- e.g. ``compute_metrics``'s
    output, evaluated at a chosen threshold -- not a ``bootstrap_metrics``
    dict. Meant to compare candidate architectures/hyperparameters on
    validation only: a smaller ``total_gap`` means closer to clearing every
    target *simultaneously*, which is the actual goal here. Maximizing AUC
    alone can select a config with great discrimination but poor precision at
    the recall floor the operating point needs to sit at.
    """
    targets = targets or DEFAULT_TARGETS
    gaps = {name: max(0.0, threshold - metrics.get(name, 0.0)) for name, threshold in targets.items()}
    return {
        "n_met": sum(1 for gap in gaps.values() if gap == 0.0),
        "total_gap": float(sum(gaps.values())),
        "gaps": gaps,
    }


def compute_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5,
    y_pred: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute the full metric suite for one set of predictions.

    Args:
        y_true: Binary labels, shape [N].
        y_score: Predicted probabilities, shape [N].
        threshold: Operating point for the binary metrics. Ignored if ``y_pred``
            is given.
        y_pred: Precomputed binary predictions, shape [N]. Needed when
            pooling predictions from several models/folds that each picked
            their own threshold -- there is then no single scalar threshold
            that reproduces every point's prediction, so the caller supplies
            them directly instead of ``compute_metrics`` deriving them from
            one threshold applied uniformly.
    """
    y_true = np.asarray(y_true).ravel().astype(int)
    y_score = np.asarray(y_score).ravel().astype(float)
    y_pred = (y_score >= threshold).astype(int) if y_pred is None else np.asarray(y_pred).ravel().astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    both_classes = len(np.unique(y_true)) > 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    return {
        "accuracy": (tp + tn) / len(y_true),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred) if both_classes else np.nan,
        "precision": precision,
        "recall": recall,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "npv": tn / (tn + fn) if tn + fn else 0.0,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "roc_auc": roc_auc_score(y_true, y_score) if both_classes else np.nan,
        "pr_auc": average_precision_score(y_true, y_score) if both_classes else np.nan,
        "brier": brier_score_loss(y_true, y_score) if both_classes else np.nan,
        # Cohen's kappa via sklearn; the original closed form divided by zero
        # whenever a resample produced an all-one-class prediction.
        "cohen_kappa": cohen_kappa_score(y_true, y_pred) if both_classes else np.nan,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "n": len(y_true),
        "n_positive": int(y_true.sum()),
    }


def youden_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Threshold maximising Youden's J, to be selected on validation data.

    The original pipeline evaluated at a fixed 0.5 despite training with a
    positive class weight of ~2.9, which pushes the calibrated operating point
    well away from 0.5.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    return float(thresholds[np.argmax(tpr - fpr)])


def recall_threshold(y_true: np.ndarray, y_score: np.ndarray, min_recall: float) -> float:
    """
    Highest threshold on validation whose recall (sensitivity) is >= min_recall.

    AUC is threshold-free; recall is not. Given a fixed model, a recall target
    is a matter of where the operating point sits on that model's own ROC
    curve, not of retraining. Chosen on validation, exactly like
    ``youden_threshold`` -- the test set is never touched.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    # sklearn returns thresholds in decreasing order, with fpr/tpr correspondingly
    # non-decreasing -- so the *first* index reaching min_recall is the highest
    # threshold (best specificity) that still satisfies the recall floor.
    feasible = np.flatnonzero(tpr >= min_recall)
    if len(feasible) == 0:
        # No threshold reaches min_recall (only possible if the model's ROC
        # curve never gets there); fall back to the point closest to it.
        return float(thresholds[np.argmax(tpr)])
    return float(thresholds[feasible[0]])


def target_threshold(
    y_true: np.ndarray, y_score: np.ndarray,
    targets: Optional[Dict[str, float]] = None,
) -> float:
    """
    Threshold that comes closest to clearing every target at once, on validation.

    Youden and the recall floor each optimise a single axis; when the goal is a
    *balanced* point -- recall and precision both above a floor at the same
    threshold -- neither is aligned with it. This scans every candidate
    threshold and picks the one whose metrics clear the most targets, breaking
    ties by the smallest total shortfall (``target_score``). Chosen on
    validation only, exactly like the other thresholds here. Returns 0.5 when a
    single class is present (no meaningful sweep).
    """
    y_true = np.asarray(y_true).ravel().astype(int)
    y_score = np.asarray(y_score).ravel().astype(float)
    if len(np.unique(y_true)) < 2:
        return 0.5
    # Midpoints between sorted unique scores are the only thresholds that change
    # the confusion matrix; add the extremes so all-positive/all-negative are seen.
    uniq = np.unique(y_score)
    mids = (uniq[:-1] + uniq[1:]) / 2 if len(uniq) > 1 else uniq
    candidates = np.concatenate([[0.0], mids, [1.0]])

    best_thr, best_n_met, best_gap = 0.5, -1, np.inf
    for thr in candidates:
        score = target_score(compute_metrics(y_true, y_score, thr), targets)
        # Prefer more targets met; break ties by the smaller total shortfall.
        if score["n_met"] > best_n_met or (
            score["n_met"] == best_n_met and score["total_gap"] < best_gap
        ):
            best_thr, best_n_met, best_gap = float(thr), score["n_met"], score["total_gap"]
    return best_thr


def _stratified_resample(y_true: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Draw a bootstrap sample that preserves the number of cases per class.

    Simple resampling of a 75-patient test set with 28 positives produces a
    single-class draw often enough to matter; AUC is undefined there.
    """
    indices = []
    for label in np.unique(y_true):
        pool = np.flatnonzero(y_true == label)
        indices.append(rng.choice(pool, size=len(pool), replace=True))
    return np.concatenate(indices)


def bootstrap_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    n_iterations: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
    stratified: bool = True,
    y_pred: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Bootstrap every metric and return point estimates with confidence intervals.

    Returns a dict keyed by metric name, each holding the point estimate
    (computed once on the full sample, not the bootstrap mean), the percentile
    interval, the BCa interval, and the standard error.

    Args:
        y_pred: Precomputed binary predictions, shape [N]. Pass this instead
            of relying on ``threshold`` when the samples were pooled from
            several models/folds that each chose their own operating point
            (e.g. pooled nested cross-validation predictions) -- every
            resample then reuses each point's own prediction rather than
            re-thresholding a mix of incompatible score scales.
    """
    y_true = np.asarray(y_true).ravel().astype(int)
    y_score = np.asarray(y_score).ravel().astype(float)
    y_pred = None if y_pred is None else np.asarray(y_pred).ravel().astype(int)
    rng = np.random.default_rng(seed)

    point = compute_metrics(y_true, y_score, threshold, y_pred=y_pred)
    metric_names = [k for k, v in point.items() if isinstance(v, float) or k in ("tp", "tn", "fp", "fn")]

    draws: Dict[str, list] = {name: [] for name in metric_names}
    for _ in range(n_iterations):
        if stratified:
            idx = _stratified_resample(y_true, rng)
        else:
            idx = rng.integers(0, len(y_true), len(y_true))
        sample = compute_metrics(y_true[idx], y_score[idx], threshold,
                                 y_pred=None if y_pred is None else y_pred[idx])
        for name in metric_names:
            draws[name].append(sample[name])

    results = {}
    for name in metric_names:
        values = np.asarray(draws[name], dtype=float)
        finite = values[np.isfinite(values)]
        estimate = point[name]

        if len(finite) < 2:
            results[name] = {"estimate": estimate, "ci_low": np.nan, "ci_high": np.nan,
                             "se": np.nan, "n_valid": len(finite)}
            continue

        lower = float(np.percentile(finite, 100 * alpha / 2))
        upper = float(np.percentile(finite, 100 * (1 - alpha / 2)))
        results[name] = {
            "estimate": float(estimate),
            "ci_low": lower,
            "ci_high": upper,
            "bca_low": np.nan,
            "bca_high": np.nan,
            "se": float(finite.std(ddof=1)),
            "n_valid": int(len(finite)),
        }

        # BCa: bias correction from the bootstrap distribution, acceleration
        # from the jackknife. Falls back to the percentile interval when the
        # statistic is degenerate.
        try:
            bca_low, bca_high = _bca_interval(
                y_true, y_score, threshold, name, estimate, finite, alpha, y_pred=y_pred
            )
            results[name]["bca_low"] = bca_low
            results[name]["bca_high"] = bca_high
        except (ValueError, FloatingPointError, ZeroDivisionError):
            results[name]["bca_low"] = lower
            results[name]["bca_high"] = upper

    return results


def _bca_interval(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    name: str,
    estimate: float,
    draws: np.ndarray,
    alpha: float,
    y_pred: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """Bias-corrected and accelerated interval for one metric."""
    proportion_below = float((draws < estimate).mean())
    if proportion_below <= 0 or proportion_below >= 1:
        raise ValueError("degenerate bootstrap distribution")
    z0 = stats.norm.ppf(proportion_below)

    # Leave-one-out jackknife for the acceleration term.
    jackknife = []
    for i in range(len(y_true)):
        keep = np.arange(len(y_true)) != i
        if len(np.unique(y_true[keep])) < 2:
            continue
        jackknife.append(compute_metrics(
            y_true[keep], y_score[keep], threshold,
            y_pred=None if y_pred is None else y_pred[keep],
        )[name])
    jackknife = np.asarray(jackknife, dtype=float)
    jackknife = jackknife[np.isfinite(jackknife)]
    if len(jackknife) < 2:
        raise ValueError("jackknife degenerate")

    deviations = jackknife.mean() - jackknife
    denominator = 6.0 * (deviations**2).sum() ** 1.5
    acceleration = (deviations**3).sum() / denominator if denominator else 0.0

    def adjust(z_alpha: float) -> float:
        adjusted = z0 + (z0 + z_alpha) / (1 - acceleration * (z0 + z_alpha))
        return float(np.clip(stats.norm.cdf(adjusted) * 100, 0.0, 100.0))

    low = np.percentile(draws, adjust(stats.norm.ppf(alpha / 2)))
    high = np.percentile(draws, adjust(stats.norm.ppf(1 - alpha / 2)))
    return float(low), float(high)


# --------------------------------------------------------------------------
# DeLong's test for two correlated ROC curves.
# Implements the fast algorithm of Sun & Xu (2014), IEEE SPL 21(11):1389-1393.
# --------------------------------------------------------------------------

def _midrank(x: np.ndarray) -> np.ndarray:
    """Rank with ties averaged."""
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    ranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def _fast_delong(predictions: np.ndarray, n_positive: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute AUCs and their covariance matrix.

    Args:
        predictions: [n_models, n_samples], positives first.
        n_positive: Number of positive samples.
    """
    m, n = n_positive, predictions.shape[1] - n_positive
    positive = predictions[:, :m]
    negative = predictions[:, m:]
    k = predictions.shape[0]

    tx = np.array([_midrank(positive[r]) for r in range(k)])
    ty = np.array([_midrank(negative[r]) for r in range(k)])
    tz = np.array([_midrank(predictions[r]) for r in range(k)])

    aucs = (tz[:, :m].sum(axis=1) - m * (m + 1) / 2) / (m * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    covariance = sx / m + sy / n
    return aucs, np.atleast_2d(covariance)


def delong_roc_test(
    y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray
) -> Dict[str, float]:
    """
    Test whether two models' AUCs differ, on the same patients.

    Args:
        y_true: Binary labels.
        score_a, score_b: Predicted probabilities from the two models.
    Returns:
        Both AUCs, their difference, the z statistic and a two-sided p-value.
    """
    y_true = np.asarray(y_true).ravel().astype(int)
    order = np.argsort(-y_true, kind="stable")  # positives first
    n_positive = int(y_true.sum())
    if n_positive == 0 or n_positive == len(y_true):
        raise ValueError("DeLong requires both classes to be present")

    predictions = np.vstack([
        np.asarray(score_a).ravel()[order],
        np.asarray(score_b).ravel()[order],
    ])
    aucs, covariance = _fast_delong(predictions, n_positive)

    contrast = np.array([[1.0, -1.0]])
    variance = float(contrast @ covariance @ contrast.T)
    difference = float(aucs[0] - aucs[1])
    if variance <= 0:
        z, p_value = 0.0, 1.0
    else:
        z = difference / np.sqrt(variance)
        p_value = float(2 * stats.norm.sf(abs(z)))

    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "auc_difference": difference,
        "z": float(z),
        "p_value": p_value,
    }


def format_ci(result: Dict[str, float], digits: int = 3, kind: str = "bca") -> str:
    """Render one metric as ``estimate [low-high]`` for tables."""
    low = result.get(f"{kind}_low", result.get("ci_low"))
    high = result.get(f"{kind}_high", result.get("ci_high"))
    return f"{result['estimate']:.{digits}f} [{low:.{digits}f}-{high:.{digits}f}]"


def summarize(
    results: Dict[str, Dict[str, float]],
    metrics: Optional[Sequence[str]] = None,
    kind: str = "bca",
) -> Dict[str, str]:
    """Render a bootstrap result dict as formatted strings."""
    metrics = metrics or ("roc_auc", "pr_auc", "balanced_accuracy", "f1", "recall", "specificity")
    return {name: format_ci(results[name], kind=kind) for name in metrics if name in results}
