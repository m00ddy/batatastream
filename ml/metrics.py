"""Classification metrics from confusion counts (pure Python, no Spark).

The Spark side (``ml.evaluate``) reduces a scored DataFrame to a small dictionary of
``(true label, predicted label) -> number of rows``; everything else happens here, so the
arithmetic can be unit-tested without a SparkSession.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

Counts = Mapping[tuple[str, str], int]


def report(counts: Counts, labels: Sequence[str]) -> dict:
    """Accuracy, macro F1 and per-label precision, recall, F1 and support.

    Args:
        counts: ``(true label, predicted label) -> rows``. Pairs whose true or predicted
            label is not in ``labels`` are ignored.
        labels: the classes to report, in display order.

    A label with no predictions has precision 0.0, one with no true rows has recall 0.0.
    ``macro_f1`` averages the F1 of the labels that have at least one true row, so a class
    missing from a source does not drag that source's score down.
    """
    known = set(labels)
    pairs = {k: n for k, n in counts.items() if k[0] in known and k[1] in known}
    total = sum(pairs.values())
    per_label = {}
    for label in labels:
        tp = pairs.get((label, label), 0)
        support = sum(n for (true, _), n in pairs.items() if true == label)
        predicted = sum(n for (_, pred), n in pairs.items() if pred == label)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    scored = [m["f1"] for m in per_label.values() if m["support"] > 0]
    correct = sum(n for (true, pred), n in pairs.items() if true == pred)
    return {
        "rows": total,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(scored) / len(scored) if scored else 0.0,
        "per_label": per_label,
    }


def merge(counts_by_group: Mapping[str, Counts]) -> dict[tuple[str, str], int]:
    """Add the counts of several groups (for example every source) into one."""
    merged: dict[tuple[str, str], int] = {}
    for counts in counts_by_group.values():
        for key, n in counts.items():
            merged[key] = merged.get(key, 0) + n
    return merged


def markdown(title: str, reports: Mapping[str, dict]) -> str:
    """One table per group (for example per source) with per-label metrics."""
    lines = [f"## {title}", ""]
    for group, rep in reports.items():
        head = f"### {group}: {rep['rows']} rows, accuracy {rep['accuracy']:.3f}, "
        lines += [head + f"macro-F1 {rep['macro_f1']:.3f}", ""]
        lines += ["| label | precision | recall | F1 | support |", "|---|---|---|---|---|"]
        for label, m in rep["per_label"].items():
            lines.append(
                f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | "
                f"{m['f1']:.3f} | {m['support']} |"
            )
        lines.append("")
    return "\n".join(lines)
