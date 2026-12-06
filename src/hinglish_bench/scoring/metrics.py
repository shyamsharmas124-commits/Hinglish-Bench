"""Aggregate benchmark metrics (`pass@1`, `pass^k`)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence


def pass_at_1(outcomes: Sequence[bool]) -> float:
    """Compute pass@1 as the fraction of passing outcomes."""
    if not outcomes:
        return 0.0
    return sum(1 for passed in outcomes if passed) / len(outcomes)


def pass_pow_k(task_runs: Sequence[Sequence[bool]], k: int) -> float:
    """Compute pass^k consistency (fraction of tasks passing all `k` runs)."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not task_runs:
        return 0.0
    passed_tasks = sum(1 for runs in task_runs if len(runs) >= k and all(runs[:k]))
    return passed_tasks / len(task_runs)


def aggregate_pass_at_1(
    records: Sequence[tuple[str, str, bool]],
) -> dict[tuple[str, str], float]:
    """Compute pass@1 grouped by `(model_id, lang)`."""
    grouped: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for model_id, lang, passed in records:
        grouped[(model_id, lang)].append(passed)
    return {key: pass_at_1(outcomes) for key, outcomes in sorted(grouped.items())}
