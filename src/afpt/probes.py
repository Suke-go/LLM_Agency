"""Lightweight linear probes for Study 1 hidden-state artifacts.

This module is CPU-only. NumPy is required for array handling and metrics.
scikit-learn is optional and only required for fitting probe estimators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

try:  # pragma: no cover - exercised by environments without numpy.
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def require_numpy():
    """Return NumPy or raise a clear dependency error."""

    if np is None:  # pragma: no cover
        raise ImportError(
            "AF-PT probe helpers require numpy. Install numpy or skip probe tests."
        )
    return np


def require_sklearn():
    """Return sklearn classes needed for probe training."""

    try:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "AF-PT probe training requires scikit-learn. Install scikit-learn "
            "or skip sklearn-dependent probe tests."
        ) from exc
    return LinearDiscriminantAnalysis, LogisticRegression


def _validate_xy(X, y):
    xp = require_numpy()
    features = xp.asarray(X, dtype=float)
    labels = xp.asarray(y)
    if features.ndim != 2:
        raise ValueError("X must be a 2D array-like object")
    if labels.ndim != 1:
        raise ValueError("y must be a 1D array-like object")
    if features.shape[0] != labels.shape[0]:
        raise ValueError(f"X and y row counts differ: {features.shape[0]} vs {labels.shape[0]}")
    if features.shape[0] < 2:
        raise ValueError("at least two samples are required")
    return features, labels


def train_test_split(
    X,
    y,
    *,
    test_size: float | int = 0.25,
    random_state: int | None = None,
    stratify: bool = True,
) -> tuple[object, object, object, object]:
    """Split arrays into train and test partitions.

    This small local implementation keeps probe diagnostics usable without
    scikit-learn. With ``stratify=True``, each class is shuffled independently
    and contributes at least one test sample when possible.
    """

    xp = require_numpy()
    features, labels = _validate_xy(X, y)
    n_samples = labels.shape[0]
    rng = xp.random.default_rng(random_state)

    if isinstance(test_size, float):
        if not 0.0 < test_size < 1.0:
            raise ValueError("float test_size must be between 0 and 1")
        n_test = int(round(n_samples * test_size))
    else:
        n_test = int(test_size)
    n_test = max(1, min(n_samples - 1, n_test))

    if stratify:
        test_parts = []
        train_parts = []
        classes = xp.unique(labels)
        for cls in classes:
            cls_idx = xp.flatnonzero(labels == cls)
            cls_idx = rng.permutation(cls_idx)
            if cls_idx.size == 1:
                cls_test = 0
            else:
                cls_test = max(1, int(cls_idx.size * (n_test / n_samples)))
                cls_test = min(cls_idx.size - 1, cls_test)
            test_parts.append(cls_idx[:cls_test])
            train_parts.append(cls_idx[cls_test:])
        test_idx = xp.concatenate(test_parts) if test_parts else xp.array([], dtype=int)
        train_idx = xp.concatenate(train_parts) if train_parts else xp.array([], dtype=int)

        if test_idx.size == 0 or train_idx.size == 0:
            order = rng.permutation(n_samples)
            test_idx = order[:n_test]
            train_idx = order[n_test:]
    else:
        order = rng.permutation(n_samples)
        test_idx = order[:n_test]
        train_idx = order[n_test:]

    return features[train_idx], features[test_idx], labels[train_idx], labels[test_idx]


def balanced_accuracy(y_true, y_pred) -> float:
    """Compute macro recall across classes."""

    xp = require_numpy()
    true = xp.asarray(y_true)
    pred = xp.asarray(y_pred)
    if true.shape != pred.shape:
        raise ValueError(f"y_true and y_pred shapes differ: {true.shape} vs {pred.shape}")
    recalls = []
    for cls in xp.unique(true):
        mask = true == cls
        if xp.any(mask):
            recalls.append(float(xp.mean(pred[mask] == cls)))
    if not recalls:
        raise ValueError("balanced_accuracy requires at least one label")
    return float(xp.mean(recalls))


def auroc(y_true, scores, *, positive_label=None) -> float:
    """Compute binary AUROC from labels and continuous scores.

    Ties receive average ranks. ``scores`` should increase with confidence in
    the positive class.
    """

    xp = require_numpy()
    true = xp.asarray(y_true)
    score = xp.asarray(scores, dtype=float)
    if true.ndim != 1 or score.ndim != 1:
        raise ValueError("y_true and scores must be 1D arrays")
    if true.shape[0] != score.shape[0]:
        raise ValueError("y_true and scores must have equal length")

    classes = xp.unique(true)
    if classes.size != 2:
        raise ValueError("auroc currently supports binary labels only")
    pos = classes[-1] if positive_label is None else positive_label
    is_pos = true == pos
    n_pos = int(xp.count_nonzero(is_pos))
    n_neg = int(true.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("auroc requires at least one positive and one negative sample")

    order = xp.argsort(score, kind="mergesort")
    sorted_scores = score[order]
    ranks = xp.empty(score.shape[0], dtype=float)
    start = 0
    while start < score.shape[0]:
        end = start + 1
        while end < score.shape[0] and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end

    rank_sum_pos = float(ranks[is_pos].sum())
    u_stat = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def _decision_scores(estimator, X):
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
    elif hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        scores = proba[:, 1] if proba.ndim == 2 and proba.shape[1] == 2 else proba
    else:
        raise ValueError("estimator must expose decision_function or predict_proba")

    xp = require_numpy()
    arr = xp.asarray(scores, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr[:, 1]
    return arr.reshape(-1)


@dataclass(frozen=True)
class ProbeResult:
    """Fitted probe and held-out diagnostics."""

    estimator: object
    kind: str
    labels: tuple
    train_size: int
    test_size: int
    balanced_accuracy: float
    auroc: float | None


def fit_linear_probe(
    X,
    y,
    *,
    kind: str = "lda",
    test_size: float | int = 0.25,
    random_state: int | None = None,
    stratify: bool = True,
    max_iter: int = 1000,
) -> ProbeResult:
    """Fit an LDA or logistic linear probe and evaluate on a held-out split."""

    xp = require_numpy()
    LinearDiscriminantAnalysis, LogisticRegression = require_sklearn()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    if kind == "lda":
        estimator = LinearDiscriminantAnalysis()
    elif kind in {"logistic", "logreg"}:
        estimator = LogisticRegression(max_iter=max_iter, class_weight="balanced")
    else:
        raise ValueError("kind must be 'lda', 'logistic', or 'logreg'")

    estimator.fit(X_train, y_train)
    pred = estimator.predict(X_test)
    ba = balanced_accuracy(y_test, pred)

    labels = tuple(xp.unique(y))
    auc = None
    if len(labels) == 2:
        auc = auroc(y_test, _decision_scores(estimator, X_test), positive_label=labels[-1])

    return ProbeResult(
        estimator=estimator,
        kind=kind,
        labels=labels,
        train_size=int(y_train.shape[0]),
        test_size=int(y_test.shape[0]),
        balanced_accuracy=ba,
        auroc=auc,
    )


def permutation_test(
    statistic_fn: Callable,
    X,
    y,
    *,
    n_permutations: int = 256,
    random_state: int | None = None,
    alternative: str = "greater",
) -> dict:
    """Permutation-test skeleton for probe diagnostics.

    ``statistic_fn(X, y)`` should return a scalar, such as held-out balanced
    accuracy from a fixed train/test protocol. Labels are permuted while
    features are kept fixed.
    """

    xp = require_numpy()
    features, labels = _validate_xy(X, y)
    if n_permutations <= 0:
        raise ValueError("n_permutations must be positive")
    if alternative not in {"greater", "less", "two-sided"}:
        raise ValueError("alternative must be 'greater', 'less', or 'two-sided'")

    rng = xp.random.default_rng(random_state)
    observed = float(statistic_fn(features, labels))
    null_stats = []
    for _ in range(n_permutations):
        null_stats.append(float(statistic_fn(features, rng.permutation(labels))))
    null = xp.asarray(null_stats, dtype=float)

    if alternative == "greater":
        p_value = (xp.count_nonzero(null >= observed) + 1) / (n_permutations + 1)
    elif alternative == "less":
        p_value = (xp.count_nonzero(null <= observed) + 1) / (n_permutations + 1)
    else:
        center = float(null.mean())
        observed_delta = abs(observed - center)
        p_value = (xp.count_nonzero(xp.abs(null - center) >= observed_delta) + 1) / (
            n_permutations + 1
        )

    return {
        "observed": observed,
        "null_mean": float(null.mean()),
        "null_std": float(null.std(ddof=1)) if n_permutations > 1 else 0.0,
        "p_value": float(p_value),
        "alternative": alternative,
        "n_permutations": n_permutations,
        "null_statistics": null,
    }


def evaluate_predictions(y_true, y_pred, scores=None, *, positive_label=None) -> dict:
    """Return standard held-out probe metrics."""

    metrics = {"balanced_accuracy": balanced_accuracy(y_true, y_pred)}
    if scores is not None:
        metrics["auroc"] = auroc(y_true, scores, positive_label=positive_label)
    return metrics
