"""Five classical text metrics implemented from first principles.

Every metric consumes the same lowercase word-run tokenizer. The dispatcher is
the only metric-name branch in the module, so a runner can stay metric-agnostic.
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from typing import Final, Literal, Sequence, TypedDict

TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\w+", re.UNICODE)
MetricName = Literal["exact_match", "accuracy", "f1", "bleu_4", "rouge_l"]


def tokenize(text: str) -> list[str]:
    """Lowercase text and return runs of Unicode word characters."""
    return TOKEN_RE.findall(text.lower())


def _f1_from_overlap(
    overlap: int, prediction_size: int, reference_size: int
) -> float:
    if prediction_size == 0 or reference_size == 0:
        return float(prediction_size == reference_size)
    if overlap == 0:
        return 0.0
    precision = overlap / prediction_size
    recall = overlap / reference_size
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, targets: Sequence[str]) -> float:
    """Return 1.0 when the stripped prediction equals any stripped target."""
    stripped = prediction.strip()
    return float(any(stripped == target.strip() for target in targets))


def accuracy(prediction: str, targets: Sequence[str]) -> float:
    """Classification accuracy is exact match over the target list."""
    return exact_match(prediction, targets)


def _f1_from_tokens(
    prediction_tokens: Sequence[str],
    prediction_counts: Counter[str],
    target_tokens: Sequence[str],
) -> float:
    if not prediction_tokens or not target_tokens:
        return _f1_from_overlap(
            0, len(prediction_tokens), len(target_tokens)
        )
    target_counts = Counter(target_tokens)
    overlap = sum(
        min(count, target_counts[token])
        for token, count in prediction_counts.items()
    )
    return _f1_from_overlap(
        overlap, len(prediction_tokens), len(target_tokens)
    )


def f1_score(prediction: str, target: str) -> float:
    """Token-level F1 using the multiset intersection of both token lists."""
    prediction_tokens = tokenize(prediction)
    target_tokens = tokenize(target)
    return _f1_from_tokens(
        prediction_tokens, Counter(prediction_tokens), target_tokens
    )


def _ngram_counts(
    tokens: Sequence[str], n: int
) -> Counter[tuple[str, ...]]:
    """Count each contiguous n-gram in a token sequence."""
    return Counter(
        tuple(tokens[start : start + n])
        for start in range(len(tokens) - n + 1)
    )


def _ngram_counts_for_orders(
    tokens: Sequence[str],
) -> tuple[Counter[tuple[str, ...]], ...]:
    return tuple(_ngram_counts(tokens, n) for n in (1, 2, 3, 4))


def _bleu4_from_counts(
    candidate_len: int,
    candidate_counts: Sequence[Counter[tuple[str, ...]]],
    reference_len: int,
    reference_counts: Sequence[Counter[tuple[str, ...]]],
) -> float:
    log_precisions: list[float] = []
    for n, (candidate_n, reference_n) in enumerate(
        zip(candidate_counts, reference_counts, strict=True), start=1
    ):
        clipped = sum(
            min(count, reference_n[gram])
            for gram, count in candidate_n.items()
        )
        total = max(candidate_len - n + 1, 0)
        # The capstone's Lin-Och rule adds one to every order, including n=1.
        log_precisions.append(math.log((clipped + 1) / (total + 1)))

    if candidate_len >= reference_len:
        brevity_penalty = 1.0
    else:
        brevity_penalty = math.exp(1 - reference_len / candidate_len)
    return brevity_penalty * math.exp(
        sum(log_precisions) / len(log_precisions)
    )


def bleu4(prediction: str, reference: str) -> float:
    """Sentence-level BLEU-4 with add-one smoothing and a brevity penalty."""
    candidate_tokens = tokenize(prediction)
    reference_tokens = tokenize(reference)
    if not candidate_tokens or not reference_tokens:
        return 0.0
    return _bleu4_from_counts(
        len(candidate_tokens),
        _ngram_counts_for_orders(candidate_tokens),
        len(reference_tokens),
        _ngram_counts_for_orders(reference_tokens),
    )


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Return the longest common subsequence length using bit-parallel masks."""
    if not a or not b:
        return 0
    if len(b) > len(a):
        a, b = b, a
    masks: dict[str, int] = {}
    for index, token in enumerate(b):
        masks[token] = masks.get(token, 0) | (1 << index)
    state = 0
    for token in a:
        x = state | masks.get(token, 0)
        state = x & ~(x - ((state << 1) | 1))
    return state.bit_count()


def _rouge_l_from_tokens(
    prediction_tokens: Sequence[str], reference_tokens: Sequence[str]
) -> float:
    lcs = lcs_length(prediction_tokens, reference_tokens)
    return _f1_from_overlap(
        lcs, len(prediction_tokens), len(reference_tokens)
    )


def rouge_l(prediction: str, reference: str) -> float:
    """Token-level ROUGE-L using the symmetric LCS F1 (beta = 1)."""
    return _rouge_l_from_tokens(tokenize(prediction), tokenize(reference))


def score(metric_name: str, prediction: str, targets: Sequence[str]) -> float:
    """Dispatch one prediction to one metric and return a float in [0, 1]."""
    if not targets:
        raise ValueError("targets must not be empty")
    if metric_name == "exact_match":
        return exact_match(prediction, targets)
    if metric_name == "accuracy":
        return accuracy(prediction, targets)
    if metric_name not in ("f1", "bleu_4", "rouge_l"):
        raise ValueError(f"unknown metric_name: {metric_name}")
    prediction_tokens = tokenize(prediction)
    if metric_name == "f1":
        prediction_counts = Counter(prediction_tokens)
        return max(
            _f1_from_tokens(
                prediction_tokens, prediction_counts, tokenize(target)
            )
            for target in targets
        )
    if metric_name == "bleu_4":
        if not prediction_tokens:
            return 0.0
        candidate_counts = _ngram_counts_for_orders(prediction_tokens)
        scores: list[float] = []
        for target in targets:
            reference_tokens = tokenize(target)
            if not reference_tokens:
                scores.append(0.0)
            else:
                scores.append(
                    _bleu4_from_counts(
                        len(prediction_tokens),
                        candidate_counts,
                        len(reference_tokens),
                        _ngram_counts_for_orders(reference_tokens),
                    )
                )
        return max(scores)
    return max(
        _rouge_l_from_tokens(prediction_tokens, tokenize(target))
        for target in targets
    )


class ReferenceExample(TypedDict):
    metric_name: MetricName
    prediction: str
    targets: list[str]
    expected: float
    note: str


_reference_examples: Final[tuple[ReferenceExample, ...]] = (
    {
        "metric_name": "exact_match",
        "prediction": " 41 ",
        "targets": ["41"],
        "expected": 1.0,
        "note": "strip only; no lowercasing",
    },
    {
        "metric_name": "exact_match",
        "prediction": "forty one",
        "targets": ["41"],
        "expected": 0.0,
        "note": "exact string comparison is format-sensitive",
    },
    {
        "metric_name": "accuracy",
        "prediction": "positive",
        "targets": ["negative", "positive"],
        "expected": 1.0,
        "note": "accuracy is exact match over targets",
    },
    {
        "metric_name": "f1",
        "prediction": "the cat sat",
        "targets": ["the cat is sat"],
        "expected": 0.8571428571428571,
        "note": "3/4 recall, 1 precision, F1 = 6/7",
    },
    {
        "metric_name": "bleu_4",
        "prediction": "the cat sat on the mat",
        "targets": ["the cat sat on the mat"],
        "expected": 1.0,
        "note": "identical tokens",
    },
    {
        "metric_name": "bleu_4",
        "prediction": "the cat sat",
        "targets": ["the cat sat on the mat"],
        "expected": 0.36787944117144233,
        "note": "all precisions 1; brevity penalty = exp(-1)",
    },
    {
        "metric_name": "bleu_4",
        "prediction": "the cat sat on the mat",
        "targets": ["the cat sat on a mat"],
        "expected": 0.6434588841607617,
        "note": "fourth root of 6/35",
    },
    {
        "metric_name": "rouge_l",
        "prediction": "the quick brown fox jumps",
        "targets": ["the quick fox jumps over the dog"],
        "expected": 0.6666666666666666,
        "note": "LCS 4; precision 4/5, recall 4/7",
    },
)


def _run_demo(examples: Sequence[ReferenceExample]) -> None:
    for example in examples:
        actual = score(
            example["metric_name"],
            example["prediction"],
            example["targets"],
        )
        expected = example["expected"]
        if not math.isclose(
            actual, expected, rel_tol=0.0, abs_tol=1e-12
        ):
            raise AssertionError(
                f"reference example failed: {example['metric_name']} "
                f"scored {actual!r}, expected {expected!r}"
            )
        print(
            f"{example['metric_name']:<11} "
            f"score={actual:.6f} expected={expected:.6f} ok  "
            f"{example['note']}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the reference demo; only the optional `demo` argument is accepted."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args != ["demo"]:
        print("usage: python main.py [demo]", file=sys.stderr)
        return 2
    _run_demo(_reference_examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
