"""Aggregate per-task eval scores into a ranked leaderboard with uncertainty.

The input is one ``EvalRun`` per ``(model, task)`` pair. Scores are already in
``[0, 1]``. Bootstrap intervals resample tasks with a seeded stdlib RNG so the
JSON report is reproducible on the same fixture.
"""

from __future__ import annotations

import math
import operator
import random
from array import array
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

PUBLIC_BOOTSTRAP_SAMPLES: Final[int] = 500
DEFAULT_ALPHA: Final[float] = 0.05
MODEL_COLUMN_WIDTH: Final[int] = 20
BOOTSTRAP_CACHE_BYTES: Final[int] = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class EvalRun:
    """One model's score on one task, before aggregation."""

    model_id: str
    task_id: str
    metric_name: str
    score: float
    category: str = ""
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class LeaderboardRow:
    """One model's aggregate row."""

    model_id: str
    mean_score: float
    mean_ci_lo: float
    mean_ci_hi: float
    win_rate: float
    tasks_completed: int
    categories: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "model_id": self.model_id,
            "mean_score": self.mean_score,
            "mean_ci_lo": self.mean_ci_lo,
            "mean_ci_hi": self.mean_ci_hi,
            "win_rate": self.win_rate,
            "tasks_completed": self.tasks_completed,
        }
        if self.categories:
            payload["categories"] = {
                name: value for name, value in sorted(self.categories.items())
            }
        return payload


@dataclass(frozen=True, slots=True)
class PairwiseDiff:
    """Paired score difference between two models on shared tasks."""

    model_a: str
    model_b: str
    mean_diff: float
    ci_lo: float
    ci_hi: float
    tasks_compared: int
    significant: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "mean_diff": self.mean_diff,
            "ci_lo": self.ci_lo,
            "ci_hi": self.ci_hi,
            "tasks_compared": self.tasks_compared,
            "significant": self.significant,
        }


@dataclass(frozen=True, slots=True)
class LeaderboardReport:
    """Leaderboard rows and pairwise comparisons with their settings."""

    rows: tuple[LeaderboardRow, ...]
    pairwise: tuple[PairwiseDiff, ...]
    alpha: float
    b: int
    seed: int | None


def _validate_alpha(alpha: float) -> float:
    try:
        value = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha must be a finite number in (0, 1)") from exc
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("alpha must be a finite number in (0, 1)")
    return value


def _validate_seed(seed: int | None) -> int | None:
    """Return a non-negative Python int seed, or None."""
    if seed is None:
        return None
    if isinstance(seed, bool):
        raise ValueError("seed must be a non-negative integer or None")
    try:
        value = operator.index(seed)
    except TypeError as exc:
        raise ValueError("seed must be a non-negative integer or None") from exc
    if value < 0:
        raise ValueError("seed must be a non-negative integer or None")
    return int(value)


def _validate_bootstrap_samples(b: int) -> int:
    if isinstance(b, bool) or not isinstance(b, int) or b < 1:
        raise ValueError("b must be a positive integer")
    return b


def _normalized_score_vector(values: Sequence[float], name: str) -> list[float]:
    materialized: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must contain numeric values")
        materialized.append(float(value))
    if not materialized:
        raise ValueError(f"{name} must contain at least one value")
    for value in materialized:
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    return materialized


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("cannot take a percentile of an empty sequence")
    position = (len(sorted_values) - 1) * q
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction


class _BootstrapIndexCache:
    """Reuse seeded bootstrap indices across intervals with the same length."""

    def __init__(self, b: int, seed: int | None) -> None:
        self._b = b
        self._seed = seed
        self._rows: dict[int, tuple[array[int], ...]] = {}
        self._bytes = 0

    def samples(self, n: int) -> Sequence[Sequence[int]]:
        if self._seed is not None:
            cached = self._rows.get(n)
            if cached is not None:
                return cached
        rng = random.Random(self._seed)
        typecode = "I" if n <= 0xFFFFFFFF else "Q"
        rows = tuple(
            array(typecode, (rng.randrange(n) for _ in range(n)))
            for _ in range(self._b)
        )
        if self._seed is not None:
            item_size = 4 if typecode == "I" else 8
            entry_bytes = self._b * n * item_size
            if self._bytes + entry_bytes <= BOOTSTRAP_CACHE_BYTES:
                self._rows[n] = rows
                self._bytes += entry_bytes
        return rows


def _bootstrap_interval_validated(
    values: Sequence[float],
    b: int,
    alpha: float,
    seed: int | None,
    bootstrap_cache: _BootstrapIndexCache,
) -> tuple[float, float]:
    n = len(values)
    if n == 1 or min(values) == max(values):
        mean = sum(values) / n
        return mean, mean
    means = [
        sum(map(values.__getitem__, sample)) / n
        for sample in bootstrap_cache.samples(n)
    ]
    means.sort()
    return _percentile(means, alpha / 2.0), _percentile(
        means, 1.0 - alpha / 2.0
    )


def _bootstrap_interval(
    values: Sequence[float],
    b: int,
    alpha: float,
    seed: int | None,
    bootstrap_cache: _BootstrapIndexCache | None = None,
) -> tuple[float, float]:
    b_value = _validate_bootstrap_samples(b)
    alpha_value = _validate_alpha(alpha)
    seed_value = _validate_seed(seed)
    cache = (
        bootstrap_cache
        if bootstrap_cache is not None
        else _BootstrapIndexCache(b_value, seed_value)
    )
    return _bootstrap_interval_validated(
        values, b_value, alpha_value, seed_value, cache
    )


def bootstrap_mean_ci(
    scores: Sequence[float],
    b: int = PUBLIC_BOOTSTRAP_SAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of per-task scores."""
    values = _normalized_score_vector(scores, "scores")
    return _bootstrap_interval(values, b, alpha, seed)


def bootstrap_pairwise_diff(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    b: int = PUBLIC_BOOTSTRAP_SAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the paired mean difference A - B."""
    a_values = _normalized_score_vector(scores_a, "scores_a")
    b_values = _normalized_score_vector(scores_b, "scores_b")
    if len(a_values) != len(b_values):
        raise ValueError("scores_a and scores_b must have the same number of values")
    differences = [a - b for a, b in zip(a_values, b_values, strict=True)]
    return _bootstrap_interval(differences, b, alpha, seed)


def _normalized_runs(runs: Sequence[EvalRun]) -> list[EvalRun]:
    normalized: list[EvalRun] = []
    seen: set[tuple[str, str]] = set()
    for run in runs:
        if not isinstance(run, EvalRun):
            raise ValueError("runs must contain EvalRun objects")
        for label, value in (
            ("model_id", run.model_id),
            ("task_id", run.task_id),
            ("metric_name", run.metric_name),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must not be empty")
        if not isinstance(run.category, str):
            raise ValueError("category must be a string")
        try:
            if isinstance(run.score, bool) or not isinstance(run.score, (int, float)):
                raise TypeError
            score = float(run.score)
        except (TypeError, ValueError) as exc:
            raise ValueError("score must be a finite number in [0, 1]") from exc
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"score must be finite and in [0, 1], got {run.score!r}")
        try:
            if isinstance(run.weight, bool) or not isinstance(run.weight, (int, float)):
                raise TypeError
            weight = float(run.weight)
        except (TypeError, ValueError) as exc:
            raise ValueError("weight must be a finite positive number") from exc
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError("weight must be a finite positive number")
        key = (run.model_id, run.task_id)
        if key in seen:
            raise ValueError(
                f"duplicate run for model={run.model_id!r}, task={run.task_id!r}"
            )
        seen.add(key)
        normalized.append(
            EvalRun(
                model_id=run.model_id,
                task_id=run.task_id,
                metric_name=run.metric_name,
                score=score,
                category=run.category,
                weight=weight,
            )
        )
    return normalized


def _group_runs(
    runs: Sequence[EvalRun],
) -> tuple[dict[str, list[EvalRun]], dict[str, dict[str, EvalRun]]]:
    by_task: dict[str, list[EvalRun]] = {}
    by_model: dict[str, dict[str, EvalRun]] = {}
    for run in runs:
        by_task.setdefault(run.task_id, []).append(run)
        by_model.setdefault(run.model_id, {})[run.task_id] = run
    return by_task, by_model


def _ordered_scores(task_map: Mapping[str, EvalRun]) -> list[float]:
    return [task_map[task_id].score for task_id in sorted(task_map)]


def win_rate(
    model_id: str,
    runs_by_task: Mapping[str, Sequence[EvalRun]],
    all_models: Collection[str],
) -> float:
    """Fraction of completed tasks where the model ties for the best score."""
    wins = 0
    total = 0
    for runs in runs_by_task.values():
        scores = {
            run.model_id: run.score for run in runs if run.model_id in all_models
        }
        if model_id not in scores:
            continue
        total += 1
        if scores[model_id] >= max(scores.values()):
            wins += 1
    return wins / total if total else 0.0


def _win_rates(
    runs_by_task: Mapping[str, Sequence[EvalRun]],
    all_models: Collection[str],
) -> dict[str, float]:
    wins = {model_id: 0 for model_id in all_models}
    total = {model_id: 0 for model_id in all_models}
    for runs in runs_by_task.values():
        scores = {
            run.model_id: run.score for run in runs if run.model_id in all_models
        }
        if not scores:
            continue
        best = max(scores.values())
        for model_id, score in scores.items():
            total[model_id] += 1
            if score >= best:
                wins[model_id] += 1
    return {
        model_id: wins[model_id] / total[model_id] if total[model_id] else 0.0
        for model_id in all_models
    }


def _category_means(task_map: Mapping[str, EvalRun]) -> dict[str, float]:
    category_scores: dict[str, list[float]] = {}
    for task_id in sorted(task_map):
        category = task_map[task_id].category
        if category:
            category_scores.setdefault(category, []).append(
                task_map[task_id].score
            )
    return {
        name: sum(values) / len(values)
        for name, values in sorted(category_scores.items())
    }


def _scores_and_means(
    by_model: Mapping[str, Mapping[str, EvalRun]],
) -> tuple[dict[str, list[float]], dict[str, float]]:
    scores_by_model: dict[str, list[float]] = {}
    means: dict[str, float] = {}
    for model_id, task_map in by_model.items():
        scores = _ordered_scores(task_map)
        scores_by_model[model_id] = scores
        means[model_id] = sum(scores) / len(scores)
    return scores_by_model, means


def _ordered_model_ids(
    by_model: Mapping[str, Mapping[str, EvalRun]],
    means: Mapping[str, float],
) -> list[str]:
    return sorted(by_model, key=lambda model_id: (-means[model_id], model_id))


def _aggregate_normalized(
    by_model: Mapping[str, Mapping[str, EvalRun]],
    scores_by_model: Mapping[str, Sequence[float]],
    means: Mapping[str, float],
    win_rates: Mapping[str, float],
    b: int,
    alpha: float,
    seed: int | None,
    bootstrap_cache: _BootstrapIndexCache,
) -> list[LeaderboardRow]:
    rows: list[LeaderboardRow] = []
    for model_id in sorted(by_model):
        task_map = by_model[model_id]
        scores = scores_by_model[model_id]
        mean_ci_lo, mean_ci_hi = _bootstrap_interval_validated(
            scores, b, alpha, seed, bootstrap_cache
        )
        rows.append(
            LeaderboardRow(
                model_id=model_id,
                mean_score=means[model_id],
                mean_ci_lo=mean_ci_lo,
                mean_ci_hi=mean_ci_hi,
                win_rate=win_rates[model_id],
                tasks_completed=len(task_map),
                categories=_category_means(task_map),
            )
        )
    rows.sort(key=lambda row: (-row.mean_score, row.model_id))
    return rows


def aggregate(
    runs: Sequence[EvalRun],
    b: int = PUBLIC_BOOTSTRAP_SAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int | None = None,
) -> list[LeaderboardRow]:
    """Aggregate runs into rows sorted by mean score, then model id."""
    checked = _normalized_runs(runs)
    b_value = _validate_bootstrap_samples(b)
    alpha_value = _validate_alpha(alpha)
    seed_value = _validate_seed(seed)
    if not checked:
        return []
    by_task, by_model = _group_runs(checked)
    scores_by_model, means = _scores_and_means(by_model)
    return _aggregate_normalized(
        by_model,
        scores_by_model,
        means,
        _win_rates(by_task, frozenset(by_model)),
        b_value,
        alpha_value,
        seed_value,
        _BootstrapIndexCache(b_value, seed_value),
    )


def _pairwise_normalized(
    by_model: Mapping[str, Mapping[str, EvalRun]],
    order: Sequence[str],
    b: int,
    alpha: float,
    seed: int | None,
    bootstrap_cache: _BootstrapIndexCache,
) -> list[PairwiseDiff]:
    pairs: list[PairwiseDiff] = []
    for index, model_a in enumerate(order):
        tasks_a = by_model[model_a]
        for model_b in order[index + 1 :]:
            tasks_b = by_model[model_b]
            shared = sorted(tasks_a.keys() & tasks_b.keys())
            if len(shared) < 2:
                continue
            differences = [
                tasks_a[task_id].score - tasks_b[task_id].score
                for task_id in shared
            ]
            ci_lo, ci_hi = _bootstrap_interval_validated(
                differences, b, alpha, seed, bootstrap_cache
            )
            pairs.append(
                PairwiseDiff(
                    model_a=model_a,
                    model_b=model_b,
                    mean_diff=sum(differences) / len(differences),
                    ci_lo=ci_lo,
                    ci_hi=ci_hi,
                    tasks_compared=len(shared),
                    significant=ci_lo > 0.0 or ci_hi < 0.0,
                )
            )
    return pairs


def pairwise_diffs(
    runs: Sequence[EvalRun],
    b: int = PUBLIC_BOOTSTRAP_SAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int | None = None,
) -> list[PairwiseDiff]:
    """Paired differences on shared tasks, in leaderboard order."""
    checked = _normalized_runs(runs)
    b_value = _validate_bootstrap_samples(b)
    alpha_value = _validate_alpha(alpha)
    seed_value = _validate_seed(seed)
    if not checked:
        return []
    _, by_model = _group_runs(checked)
    _, means = _scores_and_means(by_model)
    order = _ordered_model_ids(by_model, means)
    return _pairwise_normalized(
        by_model,
        order,
        b_value,
        alpha_value,
        seed_value,
        _BootstrapIndexCache(b_value, seed_value),
    )


def build_report(
    runs: Sequence[EvalRun],
    b: int = PUBLIC_BOOTSTRAP_SAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int | None = None,
) -> LeaderboardReport:
    """Build leaderboard rows, pairwise comparisons, and their settings."""
    b_value = _validate_bootstrap_samples(b)
    alpha_value = _validate_alpha(alpha)
    seed_value = _validate_seed(seed)
    checked = _normalized_runs(runs)
    if checked:
        by_task, by_model = _group_runs(checked)
        scores_by_model, means = _scores_and_means(by_model)
        order = _ordered_model_ids(by_model, means)
        bootstrap_cache = _BootstrapIndexCache(b_value, seed_value)
        rows = _aggregate_normalized(
            by_model,
            scores_by_model,
            means,
            _win_rates(by_task, frozenset(by_model)),
            b_value,
            alpha_value,
            seed_value,
            bootstrap_cache,
        )
        pairs = _pairwise_normalized(
            by_model,
            order,
            b_value,
            alpha_value,
            seed_value,
            bootstrap_cache,
        )
    else:
        rows = []
        pairs = []
    return LeaderboardReport(
        rows=tuple(rows),
        pairwise=tuple(pairs),
        alpha=alpha_value,
        b=b,
        seed=seed_value,
    )


def _ci_label(alpha: float) -> str:
    return f"{100.0 * (1.0 - alpha):g}% CI"


def _markdown_model(model_id: str) -> str:
    cleaned = " ".join(model_id.split())
    return cleaned[:MODEL_COLUMN_WIDTH].replace("\\", "\\\\").replace("|", r"\|")


def render_markdown(rows: Sequence[LeaderboardRow], alpha: float = DEFAULT_ALPHA) -> str:
    """Render the leaderboard as a markdown table sorted by mean score."""
    alpha_value = _validate_alpha(alpha)
    ordered = sorted(rows, key=lambda row: (-row.mean_score, row.model_id))
    lines = [
        f"| Rank | Model | Mean | {_ci_label(alpha_value)} | Win rate | Tasks |",
        "|------|-------|------|--------|----------|-------|",
    ]
    for rank, row in enumerate(ordered, start=1):
        lines.append(
            f"| {rank} | {_markdown_model(row.model_id)} | "
            f"{row.mean_score:.2f} | "
            f"{row.mean_ci_lo:.2f}-{row.mean_ci_hi:.2f} | "
            f"{row.win_rate:.2f} | {row.tasks_completed} |"
        )
    return "\n".join(lines)


def render_pairwise_markdown(
    pairs: Sequence[PairwiseDiff], alpha: float = DEFAULT_ALPHA
) -> str:
    """Render pairwise differences as a markdown table."""
    alpha_value = _validate_alpha(alpha)
    lines = [
        f"| Model A | Model B | Mean diff | {_ci_label(alpha_value)} | Significant | Tasks |",
        "|---------|---------|-----------|--------|-------------|-------|",
    ]
    for pair in pairs:
        lines.append(
            f"| {_markdown_model(pair.model_a)} | "
            f"{_markdown_model(pair.model_b)} | "
            f"{pair.mean_diff:.3f} | "
            f"{pair.ci_lo:.3f} to {pair.ci_hi:.3f} | "
            f"{'yes' if pair.significant else 'no'} | "
            f"{pair.tasks_compared} |"
        )
    return "\n".join(lines)
