"""Calibration reports: expected calibration error and Brier score.

The adapter supplies one confidence and one binary correctness value per
prediction. This module validates and aggregates them without NumPy.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

DEFAULT_BINS: Final[int] = 10


def _validate_bins(bins: int) -> int:
    if isinstance(bins, bool):
        raise ValueError("bins must be a positive integer")
    try:
        value = operator.index(bins)
    except TypeError as exc:
        raise ValueError("bins must be a positive integer") from exc
    if value < 1:
        raise ValueError("bins must be a positive integer")
    return value


def _validated_predictions(
    confidences: Sequence[float], correct: Sequence[bool | int | float]
) -> tuple[list[float], list[float]]:
    p_values: list[float] = []
    for value in confidences:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("confidences must be finite values in [0, 1]")
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("confidences must be finite values in [0, 1]") from exc
        if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
            raise ValueError("confidences must be finite values in [0, 1]")
        p_values.append(numeric)

    y_values: list[float] = []
    for value in correct:
        if isinstance(value, bool):
            numeric = float(value)
        elif isinstance(value, (int, float)):
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("correct entries must be 0 or 1") from exc
        else:
            raise ValueError("correct entries must be 0 or 1")
        if numeric not in (0.0, 1.0):
            raise ValueError("correct entries must be 0 or 1")
        y_values.append(numeric)

    if not p_values:
        raise ValueError("confidences and correct must not be empty")
    if len(p_values) != len(y_values):
        raise ValueError("confidences and correct must have the same length")
    return p_values, y_values


def _bin_predictions(
    p_values: Sequence[float],
    y_values: Sequence[float],
    bins: int,
    *,
    with_brier: bool,
) -> tuple[list[int], list[float], list[float], float]:
    counts = [0] * bins
    confidence_sums = [0.0] * bins
    correct_sums = [0.0] * bins
    brier_total = 0.0
    for confidence, outcome in zip(p_values, y_values, strict=True):
        index = min(int(confidence * bins), bins - 1)
        counts[index] += 1
        confidence_sums[index] += confidence
        correct_sums[index] += outcome
        if with_brier:
            brier_total += (confidence - outcome) ** 2
    return counts, confidence_sums, correct_sums, brier_total


def _means_from_sums(
    counts: Sequence[int],
    confidence_sums: Sequence[float],
    correct_sums: Sequence[float],
) -> tuple[list[float], list[float]]:
    mean_confidence = [0.0] * len(counts)
    mean_accuracy = [0.0] * len(counts)
    for index, count in enumerate(counts):
        if count:
            mean_confidence[index] = confidence_sums[index] / count
            mean_accuracy[index] = correct_sums[index] / count
    return mean_confidence, mean_accuracy


def _ece_from_sums(
    counts: Sequence[int],
    mean_confidence: Sequence[float],
    mean_accuracy: Sequence[float],
) -> float:
    n = sum(counts)
    return sum(
        (count / n) * abs(mean_accuracy[index] - mean_confidence[index])
        for index, count in enumerate(counts)
        if count
    )


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """One model's pooled calibration numbers and reliability bins."""

    ece: float
    brier: float
    populated_bins: int
    bins: int
    n_samples: int
    mean_confidence: tuple[float, ...]
    mean_accuracy: tuple[float, ...]
    counts: tuple[int, ...]

    @classmethod
    def from_predictions(
        cls,
        confidences: Sequence[float],
        correct: Sequence[bool | int | float],
        bins: int = DEFAULT_BINS,
    ) -> CalibrationReport:
        """Pool all predictions into one count-weighted reliability report."""
        p_values, y_values = _validated_predictions(confidences, correct)
        validated_bins = _validate_bins(bins)
        n = len(p_values)
        counts, confidence_sums, correct_sums, brier_total = _bin_predictions(
            p_values, y_values, validated_bins, with_brier=True
        )
        mean_confidence, mean_accuracy = _means_from_sums(
            counts, confidence_sums, correct_sums
        )
        return cls(
            ece=float(_ece_from_sums(counts, mean_confidence, mean_accuracy)),
            brier=float(brier_total / n),
            populated_bins=sum(1 for count in counts if count),
            bins=validated_bins,
            n_samples=n,
            mean_confidence=tuple(mean_confidence),
            mean_accuracy=tuple(mean_accuracy),
            counts=tuple(counts),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "ece": self.ece,
            "brier": self.brier,
            "reliability": {
                "mean_confidence": list(self.mean_confidence),
                "mean_accuracy": list(self.mean_accuracy),
                "counts": list(self.counts),
            },
            "populated_bins": self.populated_bins,
            "bins": self.bins,
            "n_samples": self.n_samples,
        }


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool | int | float],
    bins: int = DEFAULT_BINS,
) -> float:
    """Return the count-weighted mean confidence/accuracy gap."""
    p_values, y_values = _validated_predictions(confidences, correct)
    validated_bins = _validate_bins(bins)
    counts, confidence_sums, correct_sums, _ = _bin_predictions(
        p_values, y_values, validated_bins, with_brier=False
    )
    mean_confidence, mean_accuracy = _means_from_sums(
        counts, confidence_sums, correct_sums
    )
    return float(_ece_from_sums(counts, mean_confidence, mean_accuracy))


def brier_score(
    confidences: Sequence[float], correct: Sequence[bool | int | float]
) -> float:
    """Return the mean squared error between confidence and binary outcome."""
    p_values, y_values = _validated_predictions(confidences, correct)
    n = len(p_values)
    return float(
        sum(
            (confidence - outcome) ** 2
            for confidence, outcome in zip(p_values, y_values, strict=True)
        )
        / n
    )
