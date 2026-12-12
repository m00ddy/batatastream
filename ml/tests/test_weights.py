"""Tests for ml.weights (pure Python, no Spark)."""

import pytest

from ml.weights import class_weights


def test_balanced_classes_get_weight_one():
    assert class_weights({0.0: 10, 1.0: 10}) == {0.0: 1.0, 1.0: 1.0}


def test_rare_class_gets_more_weight():
    weights = class_weights({0.0: 90, 1.0: 10})
    assert weights[1.0] == pytest.approx(5.0)
    assert weights[0.0] == pytest.approx(100 / 180)
    assert weights[1.0] > weights[0.0]


def test_total_weight_equals_total_rows():
    counts = {0.0: 70, 1.0: 20, 2.0: 10}
    weights = class_weights(counts)
    assert sum(weights[c] * n for c, n in counts.items()) == pytest.approx(100)


def test_empty_classes_are_skipped_and_all_empty_raises():
    assert class_weights({0.0: 4, 1.0: 0}) == {0.0: 1.0}
    with pytest.raises(ValueError):
        class_weights({0.0: 0})
