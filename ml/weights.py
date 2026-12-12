"""Class weights for imbalanced training data (pure Python, no Spark)."""

from __future__ import annotations

from collections.abc import Mapping


def class_weights(counts: Mapping[float, int]) -> dict[float, float]:
    """Weight of each class: ``total / (number of classes * rows of the class)``.

    A class with as many rows as the average gets weight 1; rarer classes get more weight.
    Classes with no rows are left out.
    """
    present = {cls: n for cls, n in counts.items() if n > 0}
    if not present:
        raise ValueError("no rows to weight")
    total = sum(present.values())
    return {cls: total / (len(present) * n) for cls, n in present.items()}
