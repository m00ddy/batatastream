"""Tests for ml.metrics (pure Python, no Spark)."""

import pytest

from ml.metrics import markdown, merge, report

LABELS = ["benign", "attack"]


def test_perfect_predictions():
    rep = report({("benign", "benign"): 3, ("attack", "attack"): 2}, LABELS)
    assert rep["rows"] == 5
    assert rep["accuracy"] == 1.0
    assert rep["macro_f1"] == 1.0


def test_precision_recall_f1():
    counts = {
        ("attack", "attack"): 6,
        ("attack", "benign"): 2,
        ("benign", "attack"): 3,
        ("benign", "benign"): 9,
    }
    attack = report(counts, LABELS)["per_label"]["attack"]
    assert attack["precision"] == pytest.approx(6 / 9)
    assert attack["recall"] == pytest.approx(6 / 8)
    assert attack["f1"] == pytest.approx(2 * (6 / 9) * (6 / 8) / ((6 / 9) + (6 / 8)))
    assert attack["support"] == 8


def test_missing_class_does_not_lower_macro_f1():
    # Only attacks in this source (like Qualifire attacks with no benign rows).
    rep = report({("attack", "attack"): 4}, LABELS)
    assert rep["per_label"]["benign"]["support"] == 0
    assert rep["macro_f1"] == 1.0


def test_label_never_predicted_has_zero_precision():
    rep = report({("attack", "benign"): 5}, LABELS)
    assert rep["per_label"]["attack"]["precision"] == 0.0
    assert rep["per_label"]["attack"]["recall"] == 0.0
    assert rep["accuracy"] == 0.0


def test_unknown_labels_are_ignored_and_empty_is_safe():
    rep = report({("other", "attack"): 9, ("attack", "attack"): 1}, LABELS)
    assert rep["rows"] == 1
    empty = report({}, LABELS)
    assert empty["rows"] == 0
    assert empty["accuracy"] == 0.0
    assert empty["macro_f1"] == 0.0


def test_merge_adds_counts():
    merged = merge({"a": {("x", "x"): 1, ("x", "y"): 2}, "b": {("x", "x"): 4}})
    assert merged == {("x", "x"): 5, ("x", "y"): 2}


def test_markdown_lists_every_group_and_label():
    reports = {"overall": report({("benign", "benign"): 1}, LABELS)}
    text = markdown("Attack vs benign", reports)
    assert "## Attack vs benign" in text
    assert "### overall: 1 rows" in text
    assert "| benign |" in text
    assert "| attack |" in text
