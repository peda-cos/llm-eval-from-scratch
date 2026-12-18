"""Perplexity and calibration metrics for an LLM eval harness.

Perplexity is the exponentiated average negative log-likelihood per token.
Calibration is measured with ECE, the Brier score, its reliability /
resolution / uncertainty decomposition, and reliability-diagram bin data.
The adapter supplies every log-probability and confidence; this module only
validates and aggregates the numbers.
"""

from __future__ import annotations

import math
import operator
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
ReliabilityData = tuple[FloatArray, FloatArray, IntArray]


def _float_vector(
    values: ArrayLike, name: str, *, allow_bool: bool = False
) -> FloatArray:
    """Convert a one-dimensional numeric array-like to float64."""
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    allowed_kinds = "iufb" if allow_bool else "iuf"
    if raw.dtype.kind not in allowed_kinds:
        raise ValueError(f"{name} must contain numeric values")
    if raw.dtype == np.float64:
        return cast(FloatArray, raw)
    return raw.astype(np.float64)


def _validated_nll(neg_log_probs: ArrayLike) -> FloatArray:
    """Validate per-token negative log-probabilities in nats."""
    nll = _float_vector(neg_log_probs, "neg_log_probs")
    if not bool(np.all(np.isfinite(nll))):
        raise ValueError("neg_log_probs must be finite")
    if bool(np.any(nll < 0.0)):
        raise ValueError(
            "neg_log_probs must be non-negative; "
            "the adapter probably returned log p instead of -log p"
        )
    return nll


def _validated_token_counts(token_counts: ArrayLike) -> IntArray:
    """Validate per-sequence token counts, rejecting truncating float input."""
    raw = np.asarray(token_counts)
    if raw.ndim != 1:
        raise ValueError("token_counts must be one-dimensional")
    if raw.size == 0:
        return np.zeros(0, dtype=np.int64)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("token_counts must contain non-negative integers")
    counts = (
        cast(IntArray, raw) if raw.dtype == np.int64 else raw.astype(np.int64)
    )
    if bool(np.any(counts < 0)):
        raise ValueError("token_counts must be non-negative")
    return counts


@dataclass(frozen=True, slots=True)
class PerplexityResult:
    """Corpus perplexity and the per-token negative log-likelihood behind it."""

    perplexity: float
    mean_nll: float
    total_nll: float
    total_tokens: int

    @classmethod
    def from_token_nll(
        cls, neg_log_probs: ArrayLike, token_counts: ArrayLike
    ) -> PerplexityResult:
        """Aggregate per-token NLL, requiring one entry per scored token.

        ``token_counts`` is per sequence; the adapter passes one NLL entry for
        every token across all sequences. A corpus with no scored tokens is
        undefined, so its perplexity and mean NLL are ``nan``.
        """
        nll = _validated_nll(neg_log_probs)
        counts = _validated_token_counts(token_counts)
        total_tokens = sum(int(count) for count in counts)
        if total_tokens != int(nll.size):
            raise ValueError(
                f"token_counts sum to {total_tokens}, "
                f"but {nll.size} per-token nll values were supplied"
            )
        total_nll = float(np.sum(nll))
        if total_tokens == 0:
            return cls(
                perplexity=float("nan"),
                mean_nll=float("nan"),
                total_nll=total_nll,
                total_tokens=0,
            )
        mean_nll = total_nll / total_tokens
        try:
            ppl = math.exp(mean_nll)
        except OverflowError:
            ppl = float("inf")
        return cls(
            perplexity=ppl,
            mean_nll=mean_nll,
            total_nll=total_nll,
            total_tokens=total_tokens,
        )


def perplexity(neg_log_probs: ArrayLike, token_counts: ArrayLike) -> float:
    """Return ``exp(sum(nll) / sum(token_counts))`` for a held-out corpus.

    The NLL values are per token in nats. A negative value violates the adapter
    contract because a log-probability cannot be positive; returning ``log p``
    instead of ``-log p`` would produce a perplexity below one.
    """
    return PerplexityResult.from_token_nll(neg_log_probs, token_counts).perplexity


def _calibration_vectors(
    confidences: ArrayLike, correct: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Validate one confidence and one binary correctness value per prediction."""
    confidence_values = _float_vector(confidences, "confidences")
    correct_values = _float_vector(correct, "correct", allow_bool=True)
    if confidence_values.size != correct_values.size:
        raise ValueError("confidences and correct must have the same length")
    if confidence_values.size:
        confidence_min = float(confidence_values.min())
        confidence_max = float(confidence_values.max())
        if not (
            math.isfinite(confidence_min) and math.isfinite(confidence_max)
        ):
            raise ValueError("confidences must be finite")
        if confidence_min < 0.0 or confidence_max > 1.0:
            raise ValueError("confidences must lie in [0, 1]")
    if not bool(np.all((correct_values == 0.0) | (correct_values == 1.0))):
        raise ValueError("correct entries must be 0 or 1")
    return confidence_values, correct_values


def _validated_bins(bins: int) -> int:
    """Accept any positive integer-like bin count; reject bool and floats."""
    if isinstance(bins, bool):
        raise ValueError("bins must be a positive integer")
    try:
        value = operator.index(bins)
    except TypeError as exc:
        raise ValueError("bins must be a positive integer") from exc
    if value < 1:
        raise ValueError("bins must be a positive integer")
    return value


def _reliability_from_arrays(
    confidences: FloatArray, correct: FloatArray, bins: int
) -> ReliabilityData:
    """Compute per-bin confidence, accuracy, and count without empty-bin warnings."""
    indices = (confidences * bins).astype(np.int64)
    np.minimum(indices, bins - 1, out=indices)
    counts = np.bincount(indices, minlength=bins)
    confidence_sums = np.bincount(indices, weights=confidences, minlength=bins)
    correct_sums = np.bincount(indices, weights=correct, minlength=bins)
    mean_confidence = np.zeros(bins, dtype=np.float64)
    mean_accuracy = np.zeros(bins, dtype=np.float64)
    populated = counts > 0
    np.divide(confidence_sums, counts, out=mean_confidence, where=populated)
    np.divide(correct_sums, counts, out=mean_accuracy, where=populated)
    return mean_confidence, mean_accuracy, np.asarray(counts, dtype=np.int64)


def _ece_from_stats(
    mean_confidence: FloatArray, mean_accuracy: FloatArray, counts: IntArray
) -> float:
    n = int(counts.sum())
    if n == 0:
        return 0.0
    populated = counts > 0
    weights = counts[populated].astype(np.float64) / float(n)
    gaps = np.abs(mean_accuracy[populated] - mean_confidence[populated])
    return float(np.sum(weights * gaps))


def _ece_from_arrays(
    confidences: FloatArray, correct: FloatArray, bins: int
) -> float:
    if confidences.size == 0:
        return 0.0
    return _ece_from_stats(
        *_reliability_from_arrays(confidences, correct, bins)
    )


def expected_calibration_error(
    confidences: ArrayLike, correct: ArrayLike, bins: int = 10
) -> float:
    """Return the count-weighted mean confidence/accuracy gap over equal-width bins.

    Confidence and correctness must be one value per prediction. Empty input is
    ``0.0``; use :class:`CalibrationReport` when the populated-bin count matters.
    """
    confidence_values, correct_values = _calibration_vectors(
        confidences, correct
    )
    return _ece_from_arrays(
        confidence_values, correct_values, _validated_bins(bins)
    )


def brier_score(confidences: ArrayLike, correct: ArrayLike) -> float:
    """Return the mean squared error between confidence and binary outcome."""
    confidence_values, correct_values = _calibration_vectors(
        confidences, correct
    )
    return _brier_from_arrays(confidence_values, correct_values)


def _brier_from_arrays(
    confidences: FloatArray, correct: FloatArray
) -> float:
    if confidences.size == 0:
        return 0.0
    difference = confidences - correct
    np.square(difference, out=difference)
    return float(np.mean(difference))


def reliability_diagram(
    confidences: ArrayLike, correct: ArrayLike, bins: int = 10
) -> ReliabilityData:
    """Return per-bin mean confidence, mean accuracy, and count.

    Unpopulated bins have zero mean confidence, zero mean accuracy, and count
    zero; plotting code should mask on ``counts > 0``. Empty input returns
    zero-filled arrays of length ``bins``.
    """
    confidence_values, correct_values = _calibration_vectors(
        confidences, correct
    )
    return _reliability_from_arrays(
        confidence_values, correct_values, _validated_bins(bins)
    )


@dataclass(frozen=True, slots=True)
class BrierDecomposition:
    """Murphy decomposition: brier = reliability - resolution + uncertainty."""

    reliability: float
    resolution: float
    uncertainty: float
    base_rate: float


def _decomposition_from_arrays(
    confidences: FloatArray, correct: FloatArray
) -> BrierDecomposition:
    if confidences.size == 0:
        return BrierDecomposition(
            reliability=0.0, resolution=0.0, uncertainty=0.0, base_rate=0.0
        )
    unique, inverse = np.unique(confidences, return_inverse=True)
    counts = np.bincount(inverse, minlength=int(unique.size)).astype(np.float64)
    accuracy = (
        np.bincount(inverse, weights=correct, minlength=int(unique.size))
        / counts
    )
    base_rate = float(np.mean(correct))
    weights = counts / float(confidences.size)
    reliability = float(np.sum(weights * np.square(unique - accuracy)))
    resolution = float(np.sum(weights * np.square(accuracy - base_rate)))
    uncertainty = base_rate * (1.0 - base_rate)
    return BrierDecomposition(
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        base_rate=base_rate,
    )


def brier_decomposition(
    confidences: ArrayLike, correct: ArrayLike
) -> BrierDecomposition:
    """Return Murphy's reliability, resolution, and uncertainty terms.

    Groups share an exact confidence value, not an equal-width ECE bin. Using a
    bin's mean confidence would leave a within-bin variance term out of the
    identity and make the decomposition disagree with the Brier score.
    """
    confidence_values, correct_values = _calibration_vectors(
        confidences, correct
    )
    return _decomposition_from_arrays(confidence_values, correct_values)


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """One model's pooled calibration numbers and bin data."""

    ece: float
    brier: float
    reliability: ReliabilityData
    decomposition: BrierDecomposition
    populated_bins: int
    bins: int
    n_samples: int

    @classmethod
    def from_predictions(
        cls, confidences: ArrayLike, correct: ArrayLike, bins: int = 10
    ) -> CalibrationReport:
        """Pool all predictions into one report for a model."""
        confidence_values, correct_values = _calibration_vectors(
            confidences, correct
        )
        validated_bins = _validated_bins(bins)
        mean_confidence, mean_accuracy, counts = _reliability_from_arrays(
            confidence_values, correct_values, validated_bins
        )
        return cls(
            ece=_ece_from_stats(mean_confidence, mean_accuracy, counts),
            brier=_brier_from_arrays(confidence_values, correct_values),
            reliability=(mean_confidence, mean_accuracy, counts),
            decomposition=_decomposition_from_arrays(
                confidence_values, correct_values
            ),
            populated_bins=int(np.count_nonzero(counts)),
            bins=validated_bins,
            n_samples=int(confidence_values.size),
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe report body; non-finite values are not expected here."""
        mean_confidence, mean_accuracy, counts = self.reliability
        return {
            "ece": float(self.ece),
            "brier": float(self.brier),
            "reliability": {
                "mean_confidence": [float(value) for value in mean_confidence],
                "mean_accuracy": [float(value) for value in mean_accuracy],
                "counts": [int(value) for value in counts],
            },
            "decomposition": {
                "reliability": float(self.decomposition.reliability),
                "resolution": float(self.decomposition.resolution),
                "uncertainty": float(self.decomposition.uncertainty),
                "base_rate": float(self.decomposition.base_rate),
            },
            "populated_bins": int(self.populated_bins),
            "bins": int(self.bins),
            "n_samples": int(self.n_samples),
        }


@dataclass(frozen=True, slots=True)
class ModelReport:
    """The runner-facing report: calibration plus held-out perplexity."""

    model: str
    calibration: CalibrationReport | None = None
    perplexity: PerplexityResult | None = None

    def metrics(self) -> dict[str, float]:
        """Return exactly the scalars a leaderboard row needs."""
        metrics: dict[str, float] = {}
        if self.calibration is not None:
            metrics["ece"] = self.calibration.ece
            metrics["brier"] = self.calibration.brier
        if self.perplexity is not None:
            metrics["perplexity"] = self.perplexity.perplexity
        return metrics

    def to_dict(self) -> dict[str, object]:
        """Serialize the full report; a zero-token perplexity remains ``nan``."""
        calibration: dict[str, object] | None = None
        if self.calibration is not None:
            calibration = self.calibration.to_dict()
        perplexity: dict[str, object] | None = None
        if self.perplexity is not None:
            perplexity = {
                "perplexity": float(self.perplexity.perplexity),
                "mean_nll": float(self.perplexity.mean_nll),
                "total_nll": float(self.perplexity.total_nll),
                "total_tokens": int(self.perplexity.total_tokens),
            }
        return {
            "model": self.model,
            "metrics": self.metrics(),
            "calibration": calibration,
            "perplexity": perplexity,
        }


def _well_calibrated_predictions() -> tuple[list[float], list[bool]]:
    confidences: list[float] = []
    correct: list[bool] = []
    for hits in range(5, 100, 10):
        confidence = hits / 100.0
        confidences.extend([confidence] * 100)
        correct.extend([True] * hits)
        correct.extend([False] * (100 - hits))
    return confidences, correct


def _demo_reports() -> tuple[ModelReport, ...]:
    held_out = PerplexityResult.from_token_nll([1.0] * 30, [7, 11, 12])
    well_confidences, well_correct = _well_calibrated_predictions()
    return tuple(
        ModelReport(
            model=name,
            calibration=CalibrationReport.from_predictions(confidences, correct),
            perplexity=held_out,
        )
        for name, confidences, correct in (
            ("well_calibrated", well_confidences, well_correct),
            ("overconfident", [0.9] * 100, [True] * 60 + [False] * 40),
            ("underconfident", [0.6] * 100, [True] * 90 + [False] * 10),
        )
    )


def _print_demo(reports: Sequence[ModelReport]) -> None:
    for report in reports:
        calibration = report.calibration
        if calibration is None:
            raise RuntimeError("demo reports must include calibration data")
        terms = calibration.decomposition
        print(
            f"model={report.model} n={calibration.n_samples} "
            f"ece={calibration.ece:.6f} brier={calibration.brier:.6f} "
            f"populated_bins={calibration.populated_bins} "
            f"reliability={terms.reliability:.6f} "
            f"resolution={terms.resolution:.6f} "
            f"uncertainty={terms.uncertainty:.6f}"
        )
    if not reports or reports[0].perplexity is None:
        raise RuntimeError("demo reports must include a held-out perplexity")
    held_out = reports[0].perplexity
    print(
        f"perplexity corpus=held_out_synthetic tokens={held_out.total_tokens} "
        f"mean_nll={held_out.mean_nll:.6f} ppl={held_out.perplexity:.6f}"
    )
    print("demo: ok")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the deterministic synthetic demo."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args != ["demo"]:
        print("usage: python main.py [demo]", file=sys.stderr)
        return 2
    _print_demo(_demo_reports())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
