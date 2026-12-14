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
from hinglish_bench.scoring.metrics import unbiased_pass_pow_k
from hinglish_bench.scoring.state_diff import (
    FAILURE_CAUSES,
    ScoredRun,
    ScoreReport,
    score_trajectory_dir,
)
from hinglish_bench.tasks.loader import load_tasks

DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 42
UNDERPOWERED_PAIRED_THRESHOLD = 20
PASS_POW_K_VALUES = (1, 2, 3)


class PassPowKResult(BaseModel):
    """Unbiased `pass^k` estimate over tasks with at least `k` `ok` runs."""

    k: int
    n_tasks: int
    value: float | None = None


class LanguageSummary(BaseModel):
    """Per-language task pass rate (majority vote), per-run pass rate, and `pass^k`."""

    lang: str
    n_tasks: int
    n_passed: int
    task_pass_rate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n_ok_runs: int = 0
    n_passed_runs: int = 0
    per_run_pass_rate: float | None = None
    per_run_ci_low: float | None = None
    per_run_ci_high: float | None = None
    pass_pow_k: dict[int, PassPowKResult] = Field(default_factory=dict)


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
    hinglish_ok_runs: int = 0
    english_ok_runs: int = 0
    per_run_hinglish_pass_rate: float | None = None
    per_run_english_pass_rate: float | None = None
    per_run_hinglish_minus_english: float | None = None
    per_run_diff_ci_low: float | None = None
    per_run_diff_ci_high: float | None = None
    underpowered: bool = False
    warning: str | None = None


class CategoryBreakdown(BaseModel):
    """Per-category task pass rate (majority vote) and paired difference."""

    category: str
    hinglish_n: int = 0
    hinglish_passed: int = 0
    hinglish_task_pass_rate: float | None = None
    english_n: int = 0
    english_passed: int = 0
    english_task_pass_rate: float | None = None
    paired_n: int = 0
    hinglish_minus_english: float | None = None


class TaskLangOutcome(BaseModel):
    """Per-language pass/run counts and majority-vote outcome for a single task."""

    ok_passes: int = 0
    ok_runs: int = 0
    error_runs: int = 0
    aborted_runs: int = 0
    majority_passed: bool | None = None
    flipping: bool = False


class TaskBreakdown(BaseModel):
    """Per-task Hinglish and English pass/run counts for surfacing flipping tasks."""

    task_id: str
    category: str
    hinglish: TaskLangOutcome = Field(default_factory=TaskLangOutcome)
    english: TaskLangOutcome = Field(default_factory=TaskLangOutcome)
    flipping: bool = False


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
    avg_steps_per_ok_run: float | None = None
    avg_tokens_per_ok_run: float | None = None
    cost_per_100_passes_usd: float | None = None
    by_language: dict[str, LanguageSummary] = Field(default_factory=dict)
    paired: PairedStats
    by_category: list[CategoryBreakdown] = Field(default_factory=list)
    by_task: list[TaskBreakdown] = Field(default_factory=list)
    failure_causes: dict[str, dict[str, int]] = Field(default_factory=dict)


class BenchmarkReport(BaseModel):
    """Top-level report artifact containing run metadata and per-model statistics."""

    runs_dir: str
    task_file: str
    task_file_hash: str
    git_commit: str
    scipy_version: str
    numpy_version: str = str(np.__version__)
    task_count: int = 0
    category_task_counts: dict[str, int] = Field(default_factory=dict)
    independently_reviewed_task_count: int = 0
    unreviewed_task_count: int = 0
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED
    collapse_rule: str = (
        "Repeated runs per (model, task, lang) are collapsed by majority vote "
        "(passes * 2 > total ok runs; ties count as fail) for task pass rate (majority vote) "
        "and McNemar; per-run pass rate, pass^k, and paired per-run difference use ok runs "
        "with two-stage / task-clustered bootstrap resampling."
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


def _bootstrap_per_run_ci(
    task_counts: list[tuple[int, int]],
    *,
    n_resamples: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Two-stage bootstrap CI: resample tasks, then resample ok runs within each task."""
    passes_arr = np.asarray([c for c, _ in task_counts], dtype=np.int64)
    totals_arr = np.asarray([n for _, n in task_counts], dtype=np.int64)
    total_runs = int(totals_arr.sum())
    point = float(passes_arr.sum() / total_runs)
    n_tasks = len(task_counts)
    if n_tasks == 1 and total_runs == 1:
        return point, point, point
    probs_arr = passes_arr / totals_arr
    task_idx = rng.integers(0, n_tasks, size=(n_resamples, n_tasks))
    drawn_totals = totals_arr[task_idx]
    drawn_passes = rng.binomial(drawn_totals, probs_arr[task_idx])
    sample_rates = drawn_passes.sum(axis=1) / drawn_totals.sum(axis=1)
    low, high = np.percentile(sample_rates, [2.5, 97.5])
    return point, float(low), float(high)


def _bootstrap_paired_per_run_diff_ci(
    paired_counts: list[tuple[tuple[int, int], tuple[int, int]]],
    *,
    n_resamples: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, float]:
    """Task-clustered two-stage bootstrap CI for paired (Hinglish - English) per-run diff."""
    hi_passes = np.asarray([hi[0] for hi, _ in paired_counts], dtype=np.int64)
    hi_totals = np.asarray([hi[1] for hi, _ in paired_counts], dtype=np.int64)
    en_passes = np.asarray([en[0] for _, en in paired_counts], dtype=np.int64)
    en_totals = np.asarray([en[1] for _, en in paired_counts], dtype=np.int64)

    hi_rate = float(hi_passes.sum() / hi_totals.sum())
    en_rate = float(en_passes.sum() / en_totals.sum())
    point_diff = hi_rate - en_rate

    n_paired = len(paired_counts)
    if n_paired == 1 and int(hi_totals[0]) == 1 and int(en_totals[0]) == 1:
        return hi_rate, en_rate, point_diff, point_diff, point_diff

    hi_probs = hi_passes / hi_totals
    en_probs = en_passes / en_totals
    task_idx = rng.integers(0, n_paired, size=(n_resamples, n_paired))

    drawn_hi_totals = hi_totals[task_idx]
    drawn_en_totals = en_totals[task_idx]
    drawn_hi_passes = rng.binomial(drawn_hi_totals, hi_probs[task_idx])
    drawn_en_passes = rng.binomial(drawn_en_totals, en_probs[task_idx])

    sample_hi = drawn_hi_passes.sum(axis=1) / drawn_hi_totals.sum(axis=1)
    sample_en = drawn_en_passes.sum(axis=1) / drawn_en_totals.sum(axis=1)
    sample_diffs = sample_hi - sample_en
    low, high = np.percentile(sample_diffs, [2.5, 97.5])
    return hi_rate, en_rate, point_diff, float(low), float(high)


def _majority_vote(outcomes: list[bool]) -> bool:
    passes = sum(1 for ok in outcomes if ok)
    return passes * 2 > len(outcomes)


def _load_trajectory_metadata(
    runs_dir: Path,
) -> dict[tuple[str, str, str, int, str], TrajectoryRecord]:
    by_key: dict[tuple[str, str, str, int, str], TrajectoryRecord] = {}
    for traj_path in sorted(runs_dir.rglob("*.jsonl")):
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
    err_by_lang_task: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    aborted_by_lang_task: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    observed_tasks: set[str] = set()
    for item in ok_scored:
        if item.task_id not in categories_by_task:
            continue
        runs_by_lang_task[item.lang][item.task_id].append(item.passed)
        observed_tasks.add(item.task_id)
    for item in err_scored:
        if item.task_id in categories_by_task:
            err_by_lang_task[item.lang][item.task_id] += 1
            observed_tasks.add(item.task_id)
    for item in aborted_scored:
        if item.task_id in categories_by_task:
            aborted_by_lang_task[item.lang][item.task_id] += 1
            observed_tasks.add(item.task_id)

    collapsed: dict[str, dict[str, bool]] = {}
    task_counts_by_lang: dict[str, dict[str, tuple[int, int]]] = {}
    for lang, task_map in runs_by_lang_task.items():
        collapsed[lang] = {}
        task_counts_by_lang[lang] = {}
        for task_id, outcomes in sorted(task_map.items()):
            collapsed[lang][task_id] = _majority_vote(outcomes)
            task_counts_by_lang[lang][task_id] = (sum(1 for ok in outcomes if ok), len(outcomes))

    by_language: dict[str, LanguageSummary] = {}
    for lang in ("hinglish", "english", *sorted(collapsed.keys())):
        if lang in by_language:
            continue
        task_results = collapsed.get(lang, {})
        if not task_results:
            continue
        vals = [int(passed) for passed in task_results.values()]
        rate, ci_low, ci_high = _bootstrap_mean_ci(
            vals,
            n_resamples=bootstrap_resamples,
            rng=rng,
        )
        lang_counts = list(task_counts_by_lang[lang].values())
        per_run_rate, per_run_low, per_run_high = _bootstrap_per_run_ci(
            lang_counts,
            n_resamples=bootstrap_resamples,
            rng=rng,
        )
        pass_pow_k_map: dict[int, PassPowKResult] = {}
        for k in PASS_POW_K_VALUES:
            pk_val, pk_n = unbiased_pass_pow_k(lang_counts, k)
            pass_pow_k_map[k] = PassPowKResult(
                k=k,
                n_tasks=pk_n,
                value=round(pk_val, 4) if pk_val is not None else None,
            )

        by_language[lang] = LanguageSummary(
            lang=lang,
            n_tasks=len(vals),
            n_passed=sum(vals),
            task_pass_rate=round(rate, 4),
            ci_low=round(ci_low, 4),
            ci_high=round(ci_high, 4),
            n_ok_runs=sum(n for _, n in lang_counts),
            n_passed_runs=sum(c for c, _ in lang_counts),
            per_run_pass_rate=round(per_run_rate, 4),
            per_run_ci_low=round(per_run_low, 4),
            per_run_ci_high=round(per_run_high, 4),
            pass_pow_k=pass_pow_k_map,
        )

    hi_map = collapsed.get("hinglish", {})
    en_map = collapsed.get("english", {})
    hi_counts_map = task_counts_by_lang.get("hinglish", {})
    en_counts_map = task_counts_by_lang.get("english", {})
    paired_task_ids = sorted(set(hi_map.keys()) & set(en_map.keys()))

    both_pass = 0
    english_only = 0
    hinglish_only = 0
    neither = 0
    diffs: list[int] = []
    paired_run_counts: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for task_id in paired_task_ids:
        hi_ok = hi_map[task_id]
        en_ok = en_map[task_id]
        diffs.append(int(hi_ok) - int(en_ok))
        paired_run_counts.append((hi_counts_map[task_id], en_counts_map[task_id]))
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
        (
            pr_hi_rate,
            pr_en_rate,
            pr_diff_point,
            pr_diff_low,
            pr_diff_high,
        ) = _bootstrap_paired_per_run_diff_ci(
            paired_run_counts,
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
            hinglish_ok_runs=sum(hi[1] for hi, _ in paired_run_counts),
            english_ok_runs=sum(en[1] for _, en in paired_run_counts),
            per_run_hinglish_pass_rate=round(pr_hi_rate, 4),
            per_run_english_pass_rate=round(pr_en_rate, 4),
            per_run_hinglish_minus_english=round(pr_diff_point, 4),
            per_run_diff_ci_low=round(pr_diff_low, 4),
            per_run_diff_ci_high=round(pr_diff_high, 4),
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
                hinglish_task_pass_rate=hi_rate,
                english_n=len(en_tasks),
                english_passed=en_passed,
                english_task_pass_rate=en_rate,
                paired_n=len(cat_paired),
                hinglish_minus_english=cat_diff,
            )
        )

    def _task_lang_outcome(lang_name: str, task_id: str) -> TaskLangOutcome:
        ok_passes, ok_runs = task_counts_by_lang.get(lang_name, {}).get(task_id, (0, 0))
        majority_passed = collapsed.get(lang_name, {}).get(task_id) if ok_runs > 0 else None
        return TaskLangOutcome(
            ok_passes=ok_passes,
            ok_runs=ok_runs,
            error_runs=err_by_lang_task[lang_name].get(task_id, 0),
            aborted_runs=aborted_by_lang_task[lang_name].get(task_id, 0),
            majority_passed=majority_passed,
            flipping=0 < ok_passes < ok_runs,
        )

    by_task: list[TaskBreakdown] = []
    for task_id in sorted(observed_tasks):
        hi_outcome = _task_lang_outcome("hinglish", task_id)
        en_outcome = _task_lang_outcome("english", task_id)
        by_task.append(
            TaskBreakdown(
                task_id=task_id,
                category=categories_by_task[task_id],
                hinglish=hi_outcome,
                english=en_outcome,
                flipping=hi_outcome.flipping or en_outcome.flipping,
            )
        )

    raw_cause_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for item in (*ok_scored, *err_scored, *aborted_scored):
        if item.passed:
            continue
        cause = item.failure_cause or (
            "aborted"
            if item.status == "aborted"
            else ("provider_error" if item.status == "error" else "other")
        )
        raw_cause_counts[item.lang][cause] += 1

    failure_causes: dict[str, dict[str, int]] = {}
    for lang_name in ("hinglish", "english", *sorted(raw_cause_counts.keys())):
        if lang_name in failure_causes or lang_name not in raw_cause_counts:
            continue
        counts_map = raw_cause_counts[lang_name]
        ordered: dict[str, int] = {
            cause: counts_map[cause] for cause in FAILURE_CAUSES if counts_map.get(cause, 0) > 0
        }
        for extra_cause in sorted(set(counts_map.keys()) - set(FAILURE_CAUSES)):
            if counts_map[extra_cause] > 0:
                ordered[extra_cause] = counts_map[extra_cause]
        if ordered:
            failure_causes[lang_name] = ordered

    ok_records = [rec for rec in all_records if rec.status == "ok"]
    avg_steps = (
        round(sum(len(rec.model_calls) for rec in ok_records) / len(ok_records), 2)
        if ok_records
        else None
    )
    avg_tokens = (
        round(sum(rec.total_tokens for rec in ok_records) / len(ok_records), 1)
        if ok_records
        else None
    )
    total_passes = sum(1 for item in ok_scored if item.passed)
    cost_per_100 = (
        round((known_cost / total_passes) * 100.0, 4)
        if all_known and total_passes > 0
        else None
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
        avg_steps_per_ok_run=avg_steps,
        avg_tokens_per_ok_run=avg_tokens,
        cost_per_100_passes_usd=cost_per_100,
        by_language=by_language,
        paired=paired_stats,
        by_category=by_category,
        by_task=by_task,
        failure_causes=failure_causes,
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
    tasks = load_tasks(task_file, skip_templates_in_pilot=True)
    categories_by_task = {task.id: task.category for task in tasks}
    category_task_counts: dict[str, int] = defaultdict(int)
    for task in tasks:
        category_task_counts[task.category] += 1
    review_path: Path | None = None
    for ancestor in task_file.resolve().parents:
        candidate_authoring = (
            ancestor / "reviews.json"
            if ancestor.name == "authoring"
            else ancestor / "authoring" / "reviews.json"
        )
        if candidate_authoring.is_file():
            review_path = candidate_authoring
            break
    if review_path is None:
        review_path = (
            task_file.parent / "reviews.json"
            if task_file.parent.name == "authoring"
            else task_file.parent.parent / "authoring" / "reviews.json"
        )
    try:
        review_records = json.loads(review_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        review_records = {}
    if not isinstance(review_records, dict):
        review_records = {}
    try:
        dataset_key = task_file.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        dataset_key = task_file.as_posix()

    def has_current_independent_approval(task: Any) -> bool:
        review = review_records.get(f"{dataset_key}::{task.id}") or review_records.get(task.id)
        if isinstance(review, dict):
            reviewer_id = review.get("reviewer_id")
            expected_hash = hashlib.sha256(task.model_dump_json().encode("utf-8")).hexdigest()
            return (
                review.get("status") == "approved"
                and review.get("reviewed_task_sha256") == expected_hash
                and isinstance(reviewer_id, str)
                and reviewer_id.casefold()
                not in {"tbd", "", "unknown", task.annotator_id.casefold()}
            )
        inline_rev = getattr(task, "reviewer_id", None)
        return (
            isinstance(inline_rev, str)
            and inline_rev.strip().casefold()
            not in {"", "tbd", "unknown", task.annotator_id.casefold()}
        )

    independently_reviewed = sum(has_current_independent_approval(task) for task in tasks)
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
        numpy_version=str(np.__version__),
        task_count=len(tasks),
        category_task_counts=dict(sorted(category_task_counts.items())),
        independently_reviewed_task_count=independently_reviewed,
        unreviewed_task_count=len(tasks) - independently_reviewed,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        model_ids=all_models,
        run_dates=all_run_dates,
        models=model_reports,
    )


def _format_task_lang_cell(outcome: TaskLangOutcome) -> str:
    if outcome.ok_runs == 0 and outcome.error_runs == 0 and outcome.aborted_runs == 0:
        return "-"
    notes: list[str] = []
    if outcome.error_runs:
        notes.append(f"{outcome.error_runs} err")
    if outcome.aborted_runs:
        notes.append(f"{outcome.aborted_runs} aborted")
    base = f"{outcome.ok_passes}/{outcome.ok_runs}"
    if not notes:
        return base
    prefix = "" if outcome.ok_runs == 0 else "+"
    return f"{base} ({prefix}{', '.join(notes)})"


def _format_majority_cell(majority_passed: bool | None) -> str:
    if majority_passed is None:
        return "n/a"
    return "PASS" if majority_passed else "FAIL"


def _format_pass_pow_k_cell(summary: LanguageSummary, k: int) -> str:
    entry = summary.pass_pow_k.get(k)
    if entry is None or entry.value is None:
        n_tasks = entry.n_tasks if entry is not None else 0
        return f"n/a (n={n_tasks})"
    return f"{entry.value:.3f} (n={entry.n_tasks})"


def format_report_markdown(report: BenchmarkReport) -> str:
    """Render a `BenchmarkReport` as concise, reproducible Markdown."""
    lines: list[str] = ["# hinglish-bench Report", ""]
    lines.append("## Metadata")
    lines.append(f"- **Models:** {', '.join(report.model_ids) or '(none)'}")
    lines.append(f"- **Runs dir:** `{report.runs_dir}`")
    lines.append(f"- **Task file:** `{report.task_file}` (sha256: `{report.task_file_hash}`)")
    lines.append(
        f"- **Task coverage:** {report.task_count} tasks; "
        f"{report.independently_reviewed_task_count} independently reviewed, "
        f"{report.unreviewed_task_count} pending review"
    )
    if report.category_task_counts:
        category_summary = ", ".join(
            f"{category}={count}" for category, count in report.category_task_counts.items()
        )
        lines.append(f"- **Tasks by category:** {category_summary}")
    lines.append(
        "- **Interpretation:** confidence intervals quantify uncertainty over this task set; "
        "they do not establish population-wide model performance."
    )
    lines.append(
        "- **Failure causes:** deterministic checks are combined with heuristic attribution; "
        "inspect messages, tool evidence, and state diffs before treating a cause as definitive."
    )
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
        f", `numpy=={report.numpy_version}`"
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

        lines.append("### Task pass rate (majority vote) by Language (95% Bootstrap CI)")
        if not model.by_language:
            lines.append("_(no ok runs)_")
        else:
            lines.append(
                "| Language | n (tasks) | Passed | Task pass rate (majority vote) | "
                "95% Bootstrap CI | ok runs |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|")
            for lang_name, summary in model.by_language.items():
                rate_s = (
                    f"{summary.task_pass_rate:.3f}" if summary.task_pass_rate is not None else "n/a"
                )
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

        lines.append(
            "### Per-Run Pass Rate (All ok Runs, 95% Two-Stage Bootstrap CI: tasks, then runs)"
        )
        if not model.by_language:
            lines.append("_(no ok runs)_")
        else:
            lines.append(
                "| Language | n (tasks) | Passed / ok runs | Per-run pass rate | 95% Bootstrap CI |"
            )
            lines.append("|---|---:|---:|---:|---:|")
            for lang_name, summary in model.by_language.items():
                pr_s = (
                    f"{summary.per_run_pass_rate:.3f}"
                    if summary.per_run_pass_rate is not None
                    else "n/a"
                )
                pr_ci_s = (
                    f"[{summary.per_run_ci_low:.3f}, {summary.per_run_ci_high:.3f}]"
                    if summary.per_run_ci_low is not None and summary.per_run_ci_high is not None
                    else "n/a"
                )
                lines.append(
                    f"| {lang_name} | {summary.n_tasks} | "
                    f"{summary.n_passed_runs}/{summary.n_ok_runs} | {pr_s} | {pr_ci_s} |"
                )
        lines.append("")

        lines.append("### pass^k by Language (Unbiased Estimator over Tasks with >= k ok Runs)")
        if not model.by_language:
            lines.append("_(no ok runs)_")
        else:
            lines.append("| Language | pass^1 | pass^2 | pass^3 |")
            lines.append("|---|---:|---:|---:|")
            for lang_name, summary in model.by_language.items():
                pk1 = _format_pass_pow_k_cell(summary, 1)
                pk2 = _format_pass_pow_k_cell(summary, 2)
                pk3 = _format_pass_pow_k_cell(summary, 3)
                lines.append(f"| {lang_name} | {pk1} | {pk2} | {pk3} |")
        lines.append("")

        lines.append("### Paired Hinglish vs English (tasks with ok runs in both languages)")
        p = model.paired
        if p.warning:
            lines.append(f"> **Warning:** {p.warning}")
            lines.append("")
        lines.append("#### Majority-Vote Collapse (Exact McNemar)")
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

        lines.append("#### Paired Per-Run Difference (Task-Clustered Bootstrap CI)")
        lines.append(
            "| Paired n (tasks) | Hinglish ok runs | English ok runs | "
            "Hinglish per-run | English per-run | Hinglish - English (per-run) | "
            "95% Task-Clustered Bootstrap CI |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        if p.n_paired == 0:
            lines.append("| 0 | 0 | 0 | n/a | n/a | n/a | n/a |")
        else:
            pr_hi_s = (
                f"{p.per_run_hinglish_pass_rate:.3f}"
                if p.per_run_hinglish_pass_rate is not None
                else "n/a"
            )
            pr_en_s = (
                f"{p.per_run_english_pass_rate:.3f}"
                if p.per_run_english_pass_rate is not None
                else "n/a"
            )
            pr_diff_s = (
                f"{p.per_run_hinglish_minus_english:+.3f}"
                if p.per_run_hinglish_minus_english is not None
                else "n/a"
            )
            pr_ci_s = (
                f"[{p.per_run_diff_ci_low:+.3f}, {p.per_run_diff_ci_high:+.3f}]"
                if p.per_run_diff_ci_low is not None and p.per_run_diff_ci_high is not None
                else "n/a"
            )
            lines.append(
                f"| {p.n_paired} | {p.hinglish_ok_runs} | {p.english_ok_runs} | "
                f"{pr_hi_s} | {pr_en_s} | {pr_diff_s} | {pr_ci_s} |"
            )
        lines.append("")

        lines.append("### Per-Category Breakdown (Majority Vote)")
        if not model.by_category:
            lines.append("_(no categorized ok runs)_")
        else:
            lines.append(
                "| Category | Hinglish n | Hinglish task pass rate | English n | "
                "English task pass rate | Paired n | Hinglish - English |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for cat in model.by_category:
                hi_r = (
                    f"{cat.hinglish_task_pass_rate:.3f}"
                    if cat.hinglish_task_pass_rate is not None
                    else "n/a"
                )
                en_r = (
                    f"{cat.english_task_pass_rate:.3f}"
                    if cat.english_task_pass_rate is not None
                    else "n/a"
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

        lines.append("### Per-Task Breakdown (Passes / ok Runs)")
        if not model.by_task:
            lines.append("_(no task runs)_")
        else:
            lines.append(
                "| Task | Category | Hinglish (pass/ok) | Hinglish majority | "
                "English (pass/ok) | English majority | Flipping |"
            )
            lines.append("|---|---|---|---|---|---|---|")
            for task_row in model.by_task:
                hi_cell = _format_task_lang_cell(task_row.hinglish)
                hi_maj = _format_majority_cell(task_row.hinglish.majority_passed)
                en_cell = _format_task_lang_cell(task_row.english)
                en_maj = _format_majority_cell(task_row.english.majority_passed)
                flip_parts: list[str] = []
                if task_row.hinglish.flipping:
                    flip_parts.append("hinglish")
                if task_row.english.flipping:
                    flip_parts.append("english")
                flip_cell = ", ".join(flip_parts) if flip_parts else "-"
                lines.append(
                    f"| {task_row.task_id} | {task_row.category} | {hi_cell} | {hi_maj} | "
                    f"{en_cell} | {en_maj} | {flip_cell} |"
                )
        lines.append("")

        lines.append("### Failure-Cause Counts by Language")
        lines.append(
            "Counts are triage labels inferred from stored evidence, not independent ground-truth annotations."
        )
        if not model.failure_causes:
            lines.append("_(no failed, errored, or aborted runs)_")
        else:
            langs_order: list[str] = []
            for lang_name in (
                "hinglish",
                "english",
                *sorted(model.by_language.keys() | model.failure_causes.keys()),
            ):
                if lang_name not in langs_order and (
                    lang_name in model.by_language or lang_name in model.failure_causes
                ):
                    langs_order.append(lang_name)

            seen_causes: set[str] = {
                cause for cmap in model.failure_causes.values() for cause in cmap
            }
            ordered_causes: list[str] = [c for c in FAILURE_CAUSES if c in seen_causes]
            ordered_causes.extend(sorted(seen_causes - set(FAILURE_CAUSES)))

            header_cols = " | ".join(langs_order)
            align_cols = "|".join("---:" for _ in langs_order)
            lines.append(f"| Failure cause | {header_cols} | Total |")
            lines.append(f"|---|{align_cols}|---:|")
            for cause in ordered_causes:
                row_counts = [
                    model.failure_causes.get(lang_n, {}).get(cause, 0) for lang_n in langs_order
                ]
                row_total = sum(row_counts)
                counts_str = " | ".join(str(c) for c in row_counts)
                lines.append(f"| {cause} | {counts_str} | {row_total} |")
        lines.append("")

    return "\n".join(lines)
