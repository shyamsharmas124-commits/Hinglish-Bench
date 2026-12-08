"""Statistical benchmark report generator (Markdown + JSON) over scored trajectories."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import scipy.stats
from pydantic import BaseModel, Field

from hinglish_bench.harness.fingerprint import DEFAULT_SEEDS_DIR
from hinglish_bench.harness.trajectory import TrajectoryRecord, load_trajectory
from hinglish_bench.scoring.state_diff import ScoredRun, ScoreReport, score_trajectory_dir
from hinglish_bench.tasks.loader import load_tasks

DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 42
UNDERPOWERED_PAIRED_THRESHOLD = 20


class LanguageSummary(BaseModel):
    """Per-language pass@1 rate with task count and 95% bootstrap CI."""

    lang: str
    n_tasks: int
    n_passed: int
    pass_at_1: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n_ok_runs: int = 0
    raw_pass_at_1: float | None = None


class PairedStats(BaseModel):
    """Paired Hinglish vs English comparison over tasks with `ok` runs in both languages."""

    n_paired: int
    both_pass: int
    english_only: int
    hinglish_only: int
    neither: int
    hinglish_minus_english: float | None = None
    diff_ci_low: float | None = None
    diff_ci_high: float | None = None
    mcnemar_p_value: float | None = None
    underpowered: bool = False
    warning: str | None = None


class CategoryBreakdown(BaseModel):
    """Per-category pass@1 and paired Hinglish-minus-English difference."""

    category: str
    hinglish_n: int = 0
    hinglish_passed: int = 0
    hinglish_pass_at_1: float | None = None
    english_n: int = 0
    english_passed: int = 0
    english_pass_at_1: float | None = None
    paired_n: int = 0
    hinglish_minus_english: float | None = None


class ModelReport(BaseModel):
    """Full statistical evaluation summary for one `model_id`."""

    model_id: str
    run_dates: list[str] = Field(default_factory=list)
    model_params: list[dict[str, Any]] = Field(default_factory=list)
    ok_count: int = 0
    error_count: int = 0
    aborted_count: int = 0
    total_runs: int = 0
    known_cost_usd: float = 0.0
    unknown_cost_runs: int = 0
    cost_known_all: bool = True
    cost_display: str = "$0.0000"
    by_language: dict[str, LanguageSummary] = Field(default_factory=dict)
    paired: PairedStats
    by_category: list[CategoryBreakdown] = Field(default_factory=list)


class BenchmarkReport(BaseModel):
    """Top-level report artifact containing run metadata and per-model statistics."""

    runs_dir: str
    task_file: str
    task_file_hash: str
    git_commit: str
    scipy_version: str
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED
    collapse_rule: str = (
        "Repeated runs per (model, task, lang) are collapsed by majority vote "
        "(passes * 2 > total ok runs; ties count as fail)."
    )
    model_ids: list[str] = Field(default_factory=list)
    run_dates: list[str] = Field(default_factory=list)
    models: list[ModelReport] = Field(default_factory=list)


def _git_commit_sha(cwd: Path | None = None) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        sha = proc.stdout.strip()
        return sha or "unknown"
    except OSError, subprocess.SubprocessError:
        return "unknown"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bootstrap_mean_ci(
    values: list[int],
    *,
    n_resamples: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    point = float(arr.mean())
    if len(arr) == 1:
        return point, point, point
    indices = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    sample_means = arr[indices].mean(axis=1)
    low, high = np.percentile(sample_means, [2.5, 97.5])
    return point, float(low), float(high)


def _majority_vote(outcomes: list[bool]) -> bool:
    passes = sum(1 for ok in outcomes if ok)
    return passes * 2 > len(outcomes)


def _load_trajectory_metadata(
    runs_dir: Path,
) -> dict[tuple[str, str, str, int, str], TrajectoryRecord]:
    by_key: dict[tuple[str, str, str, int, str], TrajectoryRecord] = {}
    for traj_path in sorted(runs_dir.glob("*.jsonl")):
        for rec in load_trajectory(traj_path):
            key = (rec.model_id, rec.task_id, rec.lang, rec.run_index, str(traj_path))
            by_key[key] = rec
    return by_key


def _format_cost_display(records: list[TrajectoryRecord]) -> tuple[float, int, bool, str]:
    known_cost = 0.0
    unknown_runs = 0
    notes: list[str] = []
    for rec in records:
        if rec.cost_usd is not None:
            known_cost += rec.cost_usd
        if not rec.cost_known or rec.cost_usd is None:
            unknown_runs += 1
        if rec.cost_note and rec.cost_note not in notes:
            notes.append(rec.cost_note)
    known_cost = round(known_cost, 6)
    all_known = unknown_runs == 0
    if all_known:
        return known_cost, unknown_runs, True, f"${known_cost:.4f}"
    note_suffix = f" ({', '.join(notes)})" if notes else ""
    if known_cost > 0.0:
        return (
            known_cost,
            unknown_runs,
            False,
            f"unknown{note_suffix} (partial known=${known_cost:.4f}, unknown_runs={unknown_runs})",
        )
    return known_cost, unknown_runs, False, f"unknown{note_suffix}"


def _build_model_report(
    model_id: str,
    ok_scored: list[ScoredRun],
    err_scored: list[ScoredRun],
    aborted_scored: list[ScoredRun],
    all_records: list[TrajectoryRecord],
    categories_by_task: dict[str, str],
    *,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> ModelReport:
    rng = np.random.default_rng(bootstrap_seed)
    run_dates = sorted({rec.run_date for rec in all_records if rec.run_date})

    seen_params: list[dict[str, Any]] = []
    seen_param_keys: set[str] = set()
    for rec in all_records:
        key = json.dumps(rec.model_params, sort_keys=True)
        if key not in seen_param_keys:
            seen_param_keys.add(key)
            seen_params.append(rec.model_params)

    known_cost, unknown_runs, all_known, cost_display = _format_cost_display(all_records)

    # Only include tasks known in task_file for task/paired/category analysis.
    runs_by_lang_task: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    raw_runs_by_lang: dict[str, list[bool]] = defaultdict(list)
    for item in ok_scored:
        if item.task_id not in categories_by_task:
            continue
        runs_by_lang_task[item.lang][item.task_id].append(item.passed)
        raw_runs_by_lang[item.lang].append(item.passed)

    collapsed: dict[str, dict[str, bool]] = {}
    for lang, task_map in runs_by_lang_task.items():
        collapsed[lang] = {
            task_id: _majority_vote(outcomes) for task_id, outcomes in sorted(task_map.items())
        }

    by_language: dict[str, LanguageSummary] = {}
    for lang in ("hinglish", "english", *sorted(collapsed.keys())):
        if lang in by_language:
            continue
        task_results = collapsed.get(lang, {})
        raw_list = raw_runs_by_lang.get(lang, [])
        if not task_results:
            continue
        vals = [int(passed) for passed in task_results.values()]
        rate, ci_low, ci_high = _bootstrap_mean_ci(
            vals,
            n_resamples=bootstrap_resamples,
            rng=rng,
        )
        raw_rate = sum(1 for p in raw_list if p) / len(raw_list) if raw_list else None
        by_language[lang] = LanguageSummary(
            lang=lang,
            n_tasks=len(vals),
            n_passed=sum(vals),
            pass_at_1=round(rate, 4),
            ci_low=round(ci_low, 4),
            ci_high=round(ci_high, 4),
            n_ok_runs=len(raw_list),
            raw_pass_at_1=round(raw_rate, 4) if raw_rate is not None else None,
        )

    hi_map = collapsed.get("hinglish", {})
    en_map = collapsed.get("english", {})
    paired_task_ids = sorted(set(hi_map.keys()) & set(en_map.keys()))

    both_pass = 0
    english_only = 0
    hinglish_only = 0
    neither = 0
    diffs: list[int] = []
    for task_id in paired_task_ids:
        hi_ok = hi_map[task_id]
        en_ok = en_map[task_id]
        diffs.append(int(hi_ok) - int(en_ok))
        if hi_ok and en_ok:
            both_pass += 1
        elif en_ok and not hi_ok:
            english_only += 1
        elif hi_ok and not en_ok:
            hinglish_only += 1
        else:
            neither += 1

    n_paired = len(paired_task_ids)
    underpowered = n_paired < UNDERPOWERED_PAIRED_THRESHOLD
    warning_msg = (
        f"Paired n={n_paired} < {UNDERPOWERED_PAIRED_THRESHOLD}; this comparison is underpowered."
        if underpowered
        else None
    )

    if n_paired == 0:
        paired_stats = PairedStats(
            n_paired=0,
            both_pass=0,
            english_only=0,
            hinglish_only=0,
            neither=0,
            underpowered=underpowered,
            warning=warning_msg,
        )
    else:
        diff_point, diff_low, diff_high = _bootstrap_mean_ci(
            diffs,
            n_resamples=bootstrap_resamples,
            rng=rng,
        )
        discordant = hinglish_only + english_only
        if discordant == 0:
            p_val = 1.0
        else:
            test_res = scipy.stats.binomtest(
                k=hinglish_only,
                n=discordant,
                p=0.5,
                alternative="two-sided",
            )
            p_val = float(test_res.pvalue)
        paired_stats = PairedStats(
            n_paired=n_paired,
            both_pass=both_pass,
            english_only=english_only,
            hinglish_only=hinglish_only,
            neither=neither,
            hinglish_minus_english=round(diff_point, 4),
            diff_ci_low=round(diff_low, 4),
            diff_ci_high=round(diff_high, 4),
            mcnemar_p_value=round(p_val, 6),
            underpowered=underpowered,
            warning=warning_msg,
        )

    tasks_by_category: dict[str, list[str]] = defaultdict(list)
    for task_id in sorted(set(hi_map.keys()) | set(en_map.keys())):
        tasks_by_category[categories_by_task[task_id]].append(task_id)

    by_category: list[CategoryBreakdown] = []
    for category in sorted(tasks_by_category.keys()):
        cat_tasks = tasks_by_category[category]
        hi_tasks = [t for t in cat_tasks if t in hi_map]
        en_tasks = [t for t in cat_tasks if t in en_map]
        cat_paired = [t for t in cat_tasks if t in hi_map and t in en_map]

        hi_passed = sum(1 for t in hi_tasks if hi_map[t])
        en_passed = sum(1 for t in en_tasks if en_map[t])
        hi_rate = round(hi_passed / len(hi_tasks), 4) if hi_tasks else None
        en_rate = round(en_passed / len(en_tasks), 4) if en_tasks else None
        if cat_paired:
            cat_diff = round(
                sum(int(hi_map[t]) - int(en_map[t]) for t in cat_paired) / len(cat_paired),
                4,
            )
        else:
            cat_diff = None

        by_category.append(
            CategoryBreakdown(
                category=category,
                hinglish_n=len(hi_tasks),
                hinglish_passed=hi_passed,
                hinglish_pass_at_1=hi_rate,
                english_n=len(en_tasks),
                english_passed=en_passed,
                english_pass_at_1=en_rate,
                paired_n=len(cat_paired),
                hinglish_minus_english=cat_diff,
            )
        )

    return ModelReport(
        model_id=model_id,
        run_dates=run_dates,
        model_params=seen_params,
        ok_count=len(ok_scored),
        error_count=len(err_scored),
        aborted_count=len(aborted_scored),
        total_runs=len(ok_scored) + len(err_scored) + len(aborted_scored),
        known_cost_usd=known_cost,
        unknown_cost_runs=unknown_runs,
        cost_known_all=all_known,
        cost_display=cost_display,
        by_language=by_language,
        paired=paired_stats,
        by_category=by_category,
    )


def generate_report(
    runs_dir: Path,
    task_file: Path,
    *,
    seeds_dir: Path = DEFAULT_SEEDS_DIR,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> BenchmarkReport:
    """Compute statistical per-model, paired, and category report over `runs_dir`."""
    score_report: ScoreReport = score_trajectory_dir(runs_dir, task_file, seeds_dir=seeds_dir)
    tasks = load_tasks(task_file)
    categories_by_task = {task.id: task.category for task in tasks}
    traj_meta = _load_trajectory_metadata(runs_dir)

    ok_by_model: dict[str, list[ScoredRun]] = defaultdict(list)
    err_by_model: dict[str, list[ScoredRun]] = defaultdict(list)
    aborted_by_model: dict[str, list[ScoredRun]] = defaultdict(list)
    for r in score_report.runs:
        ok_by_model[r.model_id].append(r)
    for r in score_report.error_runs:
        err_by_model[r.model_id].append(r)
    for r in score_report.aborted_runs:
        aborted_by_model[r.model_id].append(r)

    records_by_model: dict[str, list[TrajectoryRecord]] = defaultdict(list)
    for rec in traj_meta.values():
        records_by_model[rec.model_id].append(rec)

    all_models = sorted(
        ok_by_model.keys() | err_by_model.keys() | aborted_by_model.keys() | records_by_model.keys()
    )
    all_run_dates = sorted({rec.run_date for rec in traj_meta.values() if rec.run_date})

    model_reports = [
        _build_model_report(
            model_id=model_id,
            ok_scored=ok_by_model[model_id],
            err_scored=err_by_model[model_id],
            aborted_scored=aborted_by_model[model_id],
            all_records=records_by_model[model_id],
            categories_by_task=categories_by_task,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
        for model_id in all_models
    ]

    return BenchmarkReport(
        runs_dir=str(runs_dir),
        task_file=str(task_file),
        task_file_hash=_file_sha256(task_file),
        git_commit=_git_commit_sha(task_file.parent),
        scipy_version=str(scipy.__version__),
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        model_ids=all_models,
        run_dates=all_run_dates,
        models=model_reports,
    )


def format_report_markdown(report: BenchmarkReport) -> str:
    """Render a `BenchmarkReport` as concise, reproducible Markdown."""
    lines: list[str] = ["# hinglish-bench Report", ""]
    lines.append("## Metadata")
    lines.append(f"- **Models:** {', '.join(report.model_ids) or '(none)'}")
    lines.append(f"- **Runs dir:** `{report.runs_dir}`")
    lines.append(f"- **Task file:** `{report.task_file}` (sha256: `{report.task_file_hash}`)")
    lines.append(f"- **Git commit:** `{report.git_commit}`")
    if report.run_dates:
        date_span = (
            report.run_dates[0]
            if len(report.run_dates) == 1
            else (
                f"{report.run_dates[0]} .. {report.run_dates[-1]} "
                f"({len(report.run_dates)} timestamps)"
            )
        )
        lines.append(f"- **Run dates:** {date_span}")
    else:
        lines.append("- **Run dates:** (none)")
    lines.append(
        f"- **Bootstrap:** {report.bootstrap_resamples} resamples (seed={report.bootstrap_seed}), "
        f"`scipy=={report.scipy_version}`"
    )
    lines.append(f"- **Aggregation rule:** {report.collapse_rule}")
    lines.append("")

    for model in report.models:
        lines.append(f"## Model: `{model.model_id}`")
        lines.append(f"- **model_params:** `{json.dumps(model.model_params, sort_keys=True)}`")
        if model.run_dates:
            m_dates = (
                model.run_dates[0]
                if len(model.run_dates) == 1
                else f"{model.run_dates[0]} .. {model.run_dates[-1]}"
            )
            lines.append(f"- **Run dates:** {m_dates}")
        lines.append(
            f"- **Run counts:** ok={model.ok_count} error={model.error_count} "
            f"aborted={model.aborted_count} total={model.total_runs}"
        )
        lines.append(f"- **Cost total:** {model.cost_display}")
        lines.append("")

        lines.append("### pass@1 by Language (95% Bootstrap CI)")
        if not model.by_language:
            lines.append("_(no ok runs)_")
        else:
            lines.append("| Language | n (tasks) | Passed | pass@1 | 95% Bootstrap CI | ok runs |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for lang_name, summary in model.by_language.items():
                rate_s = f"{summary.pass_at_1:.3f}" if summary.pass_at_1 is not None else "n/a"
                ci_s = (
                    f"[{summary.ci_low:.3f}, {summary.ci_high:.3f}]"
                    if summary.ci_low is not None and summary.ci_high is not None
                    else "n/a"
                )
                lines.append(
                    f"| {lang_name} | {summary.n_tasks} | {summary.n_passed} | "
                    f"{rate_s} | {ci_s} | {summary.n_ok_runs} |"
                )
        lines.append("")

        lines.append("### Paired Hinglish vs English (tasks with ok runs in both languages)")
        p = model.paired
        if p.warning:
            lines.append(f"> **Warning:** {p.warning}")
            lines.append("")
        lines.append(
            "| Paired n | Both pass | English only | Hinglish only | Neither | "
            "Hinglish - English | 95% Bootstrap CI | Exact McNemar p-value |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        if p.n_paired == 0:
            lines.append("| 0 | 0 | 0 | 0 | 0 | n/a | n/a | n/a |")
        else:
            diff_s = (
                f"{p.hinglish_minus_english:+.3f}"
                if p.hinglish_minus_english is not None
                else "n/a"
            )
            diff_ci_s = (
                f"[{p.diff_ci_low:+.3f}, {p.diff_ci_high:+.3f}]"
                if p.diff_ci_low is not None and p.diff_ci_high is not None
                else "n/a"
            )
            pval_s = f"{p.mcnemar_p_value:.4g}" if p.mcnemar_p_value is not None else "n/a"
            lines.append(
                f"| {p.n_paired} | {p.both_pass} | {p.english_only} | {p.hinglish_only} | "
                f"{p.neither} | {diff_s} | {diff_ci_s} | {pval_s} |"
            )
        lines.append("")

        lines.append("### Per-Category Breakdown")
        if not model.by_category:
            lines.append("_(no categorized ok runs)_")
        else:
            lines.append(
                "| Category | Hinglish n | Hinglish pass@1 | English n | English pass@1 | "
                "Paired n | Hinglish - English |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for cat in model.by_category:
                hi_r = (
                    f"{cat.hinglish_pass_at_1:.3f}" if cat.hinglish_pass_at_1 is not None else "n/a"
                )
                en_r = (
                    f"{cat.english_pass_at_1:.3f}" if cat.english_pass_at_1 is not None else "n/a"
                )
                cat_d = (
                    f"{cat.hinglish_minus_english:+.3f}"
                    if cat.hinglish_minus_english is not None
                    else "n/a"
                )
                lines.append(
                    f"| {cat.category} | {cat.hinglish_n} | {hi_r} | "
                    f"{cat.english_n} | {en_r} | {cat.paired_n} | {cat_d} |"
                )
        lines.append("")

    return "\n".join(lines)
