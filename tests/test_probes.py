from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="AF-PT probe tests require numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afpt.probes import (
    auroc,
    balanced_accuracy,
    evaluate_predictions,
    fit_linear_probe,
    permutation_test,
    require_sklearn,
    train_test_split,
)


def test_train_test_split_is_reproducible_and_stratified():
    X = np.arange(24, dtype=float).reshape(12, 2)
    y = np.array([0, 1] * 6)

    split_a = train_test_split(X, y, test_size=0.25, random_state=10)
    split_b = train_test_split(X, y, test_size=0.25, random_state=10)

    X_train, X_test, y_train, y_test = split_a
    assert X_train.shape[0] + X_test.shape[0] == 12
    assert set(y_train.tolist()) == {0, 1}
    assert set(y_test.tolist()) == {0, 1}
    for left, right in zip(split_a, split_b):
        assert left.tolist() == right.tolist()


def test_balanced_accuracy_macro_averages_class_recalls():
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 0, 1])

    assert balanced_accuracy(y_true, y_pred) == pytest.approx((0.5 + 2 / 3) / 2)


def test_auroc_handles_perfect_reversed_and_tied_scores():
    y = np.array([0, 0, 1, 1])

    assert auroc(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert auroc(y, [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert auroc(y, [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)


def test_evaluate_predictions_includes_optional_auroc():
    metrics = evaluate_predictions(
        [0, 0, 1, 1],
        [0, 1, 1, 1],
        scores=[0.1, 0.6, 0.7, 0.8],
    )

    assert metrics["balanced_accuracy"] == pytest.approx(0.75)
    assert metrics["auroc"] == pytest.approx(1.0)


def test_permutation_test_returns_reproducible_null_distribution():
    X = np.arange(20, dtype=float).reshape(10, 2)
    y = np.array([0, 1] * 5)

    def statistic(features, labels):
        return float(features[labels == 1, 0].mean() - features[labels == 0, 0].mean())

    a = permutation_test(statistic, X, y, n_permutations=8, random_state=4)
    b = permutation_test(statistic, X, y, n_permutations=8, random_state=4)

    assert a["observed"] == pytest.approx(2.0)
    assert a["null_statistics"] == pytest.approx(b["null_statistics"])
    assert 0.0 < a["p_value"] <= 1.0


def test_fit_linear_probe_with_sklearn_when_available():
    pytest.importorskip("sklearn", reason="fit_linear_probe requires scikit-learn")
    require_sklearn()

    X = np.array(
        [
            [-2.0, -1.0],
            [-1.5, -1.0],
            [-1.0, -0.5],
            [1.0, 0.5],
            [1.5, 1.0],
            [2.0, 1.0],
        ]
    )
    y = np.array([0, 0, 0, 1, 1, 1])

    result = fit_linear_probe(X, y, kind="lda", test_size=0.5, random_state=1)

    assert result.kind == "lda"
    assert result.train_size + result.test_size == 6
    assert result.balanced_accuracy >= 0.5
    assert result.auroc is None or 0.0 <= result.auroc <= 1.0
