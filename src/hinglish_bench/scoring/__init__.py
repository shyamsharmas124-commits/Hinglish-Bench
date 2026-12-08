"""Deterministic state-diff scoring and benchmark metrics."""

from hinglish_bench.scoring.metrics import aggregate_pass_at_1, pass_at_1, pass_pow_k
from hinglish_bench.scoring.report import (
    BenchmarkReport,
    CategoryBreakdown,
    LanguageSummary,
    ModelReport,
    PairedStats,
    format_report_markdown,
    generate_report,
)
from hinglish_bench.scoring.state_diff import (
    IGNORED_STATE_FIELDS,
    IGNORED_TOOL_ARG_FIELDS,
    ScoredRun,
    ScoreReport,
    StateDiffResult,
    check_must_not_do,
    compare_state,
    score_trajectory_dir,
)

__all__ = [
    "IGNORED_STATE_FIELDS",
    "IGNORED_TOOL_ARG_FIELDS",
    "BenchmarkReport",
    "CategoryBreakdown",
    "LanguageSummary",
    "ModelReport",
    "PairedStats",
    "ScoreReport",
    "ScoredRun",
    "StateDiffResult",
    "aggregate_pass_at_1",
    "check_must_not_do",
    "compare_state",
    "format_report_markdown",
    "generate_report",
    "pass_at_1",
    "pass_pow_k",
    "score_trajectory_dir",
]
