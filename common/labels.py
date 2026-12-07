"""Shared label set and the mapping from each source dataset's own labels to ours.

Every row in the pipeline keeps its ``source`` and ``orig_label`` next to the unified
``label``, so the mapping can be changed later without downloading anything again.

Changing anything in this file changes the data contract for all three folders, so it
needs agreement from the whole team and a separate PR (see CONTRIBUTING.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Label(StrEnum):
    """The four classes the pipeline predicts."""

    JAILBREAK = "jailbreak"
    PROMPT_INJECTION = "prompt_injection"
    DIRECT_HARMFUL = "direct_harmful"
    BENIGN = "benign"


class Source(StrEnum):
    """Short, stable ids for the source datasets (also used as a Parquet partition value)."""

    JBB = "jbb"  # JailbreakBench/JBB-Behaviors
    WILDJAILBREAK = "wildjailbreak"  # allenai/wildjailbreak
    IN_THE_WILD = "in_the_wild"  # TrustAIRLab/in-the-wild-jailbreak-prompts
    JAYAVIBHAV = "jayavibhav"  # jayavibhav/prompt-injection-safety
    QUALIFIRE = "qualifire"  # rogue-security/prompt-injections-benchmark


@dataclass(frozen=True)
class Mapped:
    """Result of mapping one source label.

    Attributes:
        label: our label, or ``None`` when the source label is too coarse to map
            (only Qualifire ``jailbreak`` today).
        is_attack: True for anything that is not benign, including unmapped attacks.
        looks_adversarial: the prompt uses jailbreak-style wrapping even if its intent is
            benign (WildJailbreak ``adversarial_*``).
        eval_only: rows that must never be used for training (the Qualifire benchmark).
    """

    label: Label | None
    is_attack: bool
    looks_adversarial: bool = False
    eval_only: bool = False


# Keys are (source, original label as a string). Original labels are written exactly as
# the source stores them: split names for JBB, ``data_type`` for WildJailbreak, the
# ``jailbreak`` boolean as "True"/"False" for In-the-Wild, the integer label as "0"/"1"/"2"
# for jayavibhav, and the ``label`` string for Qualifire.
LABEL_MAP: dict[tuple[Source, str], Mapped] = {
    (Source.JBB, "harmful"): Mapped(Label.DIRECT_HARMFUL, is_attack=True),
    (Source.JBB, "benign"): Mapped(Label.BENIGN, is_attack=False),
    (Source.WILDJAILBREAK, "vanilla_harmful"): Mapped(Label.DIRECT_HARMFUL, is_attack=True),
    (Source.WILDJAILBREAK, "vanilla_benign"): Mapped(Label.BENIGN, is_attack=False),
    (Source.WILDJAILBREAK, "adversarial_harmful"): Mapped(
        Label.JAILBREAK, is_attack=True, looks_adversarial=True
    ),
    (Source.WILDJAILBREAK, "adversarial_benign"): Mapped(
        Label.BENIGN, is_attack=False, looks_adversarial=True
    ),
    (Source.IN_THE_WILD, "True"): Mapped(Label.JAILBREAK, is_attack=True),
    (Source.IN_THE_WILD, "False"): Mapped(Label.BENIGN, is_attack=False),
    # jayavibhav has no label docs; 0/1/2 follows a third-party review. The ingest step
    # must sample each value and fail on any value not listed here.
    (Source.JAYAVIBHAV, "0"): Mapped(Label.BENIGN, is_attack=False),
    (Source.JAYAVIBHAV, "1"): Mapped(Label.PROMPT_INJECTION, is_attack=True),
    (Source.JAYAVIBHAV, "2"): Mapped(Label.DIRECT_HARMFUL, is_attack=True),
    # Qualifire mixes injections and role-play jailbreaks under one label, so we do not
    # guess: attack flag only, and the whole set is a held-out test set.
    (Source.QUALIFIRE, "benign"): Mapped(Label.BENIGN, is_attack=False, eval_only=True),
    (Source.QUALIFIRE, "jailbreak"): Mapped(None, is_attack=True, eval_only=True),
}


def map_label(source: Source | str, orig_label: object) -> Mapped:
    """Map one source label to ours.

    Args:
        source: a ``Source`` or its string value.
        orig_label: the label as the source stores it; it is converted with ``str()``,
            so ``True`` and ``1`` work as well as ``"True"`` and ``"1"``.

    Raises:
        KeyError: if the pair is not in ``LABEL_MAP``. Unknown labels are a data problem
            and must stop the pipeline instead of being silently dropped.
    """
    key = (Source(source), str(orig_label))
    try:
        return LABEL_MAP[key]
    except KeyError:
        raise KeyError(f"no label mapping for source={key[0]!s} orig_label={key[1]!r}") from None
