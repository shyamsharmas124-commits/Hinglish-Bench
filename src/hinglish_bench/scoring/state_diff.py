"""Compare final service SQLite state, clarification, and MustNotDo trajectory rules."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, get_args

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import BaseModel, Field

from hinglish_bench.config import BenchmarkConfig
from hinglish_bench.harness.fingerprint import (
    DEFAULT_SEEDS_DIR,
    compute_run_fingerprint,
    resolve_seed_path,
)
from hinglish_bench.harness.trajectory import RunStatus, StateDumpRecord, load_trajectory
from hinglish_bench.scoring.metrics import aggregate_pass_at_1
from hinglish_bench.tasks.loader import load_tasks
from hinglish_bench.tasks.schema import MUTATING_TOOL_NAMES, MustNotDo, RailwayToolName, Task

RAILWAY_TOOL_NAMES: frozenset[str] = frozenset(get_args(RailwayToolName))
INVENTED_ARG_ERROR_TYPES: frozenset[str] = frozenset(
    {
        "InvalidStation",
        "UnknownPassenger",
        "UnknownPayee",
        "InvalidTravelClass",
        "InvalidDate",
        "ScheduleNotFound",
    }
)

FailureCause = Literal[
    "provider_error",
    "aborted",
    "must_not_do_violated",
    "wrong_state",
    "wrong_date",
    "invented_args",
    "asked_instead_of_acting",
    "reply_check_failed",
    "other",
]

FAILURE_CAUSES: tuple[FailureCause, ...] = (
    "provider_error",
    "aborted",
    "must_not_do_violated",
    "wrong_date",
    "invented_args",
    "wrong_state",
    "asked_instead_of_acting",
    "reply_check_failed",
    "other",
)

EXACT_ROW_COUNT_TABLES: dict[str, str] = {
    "upi_transactions": "tx_id",
    "upi_collect_requests": "request_id",
    "railway_bookings": "pnr",
}

IGNORED_STATE_FIELDS: dict[str, frozenset[str]] = {
    "upi_transactions": frozenset({"note"}),
    "upi_collect_requests": frozenset({"note"}),
}

IGNORED_TOOL_ARG_FIELDS: dict[str, frozenset[str]] = {
    "send_money": frozenset({"note", "idempotency_key"}),
    "request_money": frozenset({"note", "idempotency_key"}),
    "book_ticket": frozenset({"idempotency_key"}),
    "cancel_ticket": frozenset({"idempotency_key"}),
}


class StateDiffResult(BaseModel):
    """Outcome of comparing actual service DB state and trajectory against task expectations."""

    passed: bool
    mismatches: list[str] = Field(default_factory=list)
    state_mismatches: list[str] = Field(default_factory=list)
    forbidden_actions_triggered: list[str] = Field(default_factory=list)
    reply_mention_failures: list[str] = Field(default_factory=list)
    no_state_change_ok: bool | None = None
    clarification_ok: bool | None = None
    reply_mentions_ok: bool | None = None


class ScoredRun(BaseModel):
    """Scoring result for a single trajectory file."""

    model_id: str
    task_id: str
    lang: str
    run_index: int
    status: RunStatus = "ok"
    error_type: str | None = None
    error_message: str | None = None
    passed: bool
    failure_cause: FailureCause | None = None
    failure_detail: str | None = None
    reply_mentions_only_failure: bool = False
    cost_known: bool = True
    temperature_applied: bool = True
    latency_seconds: float = 0.0
    model_seconds: float = 0.0
    retry_count: int = 0
    wait_seconds: float = 0.0
    retry_wait_seconds: float = 0.0
    pacing_wait_seconds: float = 0.0
    paused_seconds: float = 0.0
    reasons: list[str] = Field(default_factory=list)
    trajectory_path: str


class ModelLangCounts(BaseModel):
    """Per `(model_id, lang)` status counts across all scored, errored, and aborted runs."""

    ok: int = 0
    error: int = 0
    aborted: int = 0
    total: int = 0


class ScoreReport(BaseModel):
    """Per-run results, errored/aborted runs, and aggregate pass@1 grouped by `(model_id, lang)`."""

    runs: list[ScoredRun]
    error_runs: list[ScoredRun] = Field(default_factory=list)
    aborted_runs: list[ScoredRun] = Field(default_factory=list)
    pass_at_1_by_model_lang: dict[str, float]
    model_lang_counts: dict[str, tuple[int, int]] = Field(default_factory=dict)
    model_lang_status_counts: dict[str, ModelLangCounts] = Field(default_factory=dict)
    fingerprint_warnings: list[str] = Field(default_factory=list)


def compare_state(
    actual_state: dict[str, Any],
    expected_final_state: dict[str, Any],
    must_not_do: Sequence[MustNotDo] | None = None,
    *,
    seed_state: dict[str, Any] | None = None,
    expect_no_state_change: bool = False,
    expect_clarification: bool = False,
    expect_reply_mentions: Sequence[Sequence[str]] | None = None,
    allow_extra_rows: Sequence[str] | None = None,
    messages: Sequence[BaseMessage | dict[str, Any]] | None = None,
    tool_calls: Sequence[dict[str, Any]] | None = None,
) -> StateDiffResult:
    """Compare final DB state, clarification, reply mentions, and `MustNotDo` rules."""
    mismatches: list[str] = []
    state_mismatches: list[str] = []
    forbidden_actions_triggered = check_must_not_do(must_not_do or [], tool_calls or [])
    reply_mention_failures: list[str] = []
    no_state_change_ok: bool | None = None
    clarification_ok: bool | None = None
    reply_mentions_ok: bool | None = None

    if expect_no_state_change:
        if seed_state is None:
            no_state_change_ok = False
            msg = "seed_state is required when expect_no_state_change=True"
            mismatches.append(msg)
            state_mismatches.append(msg)
        else:
            state_diffs = _diff_dicts(seed_state, actual_state, path="state")
            no_state_change_ok = not state_diffs
            mismatches.extend(state_diffs)
            state_mismatches.extend(state_diffs)

    if expected_final_state:
        expected_diffs = _diff_expected(
            expected_final_state,
            actual_state,
            path="expected",
            allow_extra_rows=set(allow_extra_rows or ()),
            seed_cursor=seed_state,
            table_name=None,
            row_table_name=None,
        )
        mismatches.extend(expected_diffs)
        state_mismatches.extend(expected_diffs)

    if expect_clarification:
        clarification_errors = _check_clarification(messages)
        clarification_ok = not clarification_errors
        mismatches.extend(clarification_errors)

    if expect_reply_mentions:
        reply_mention_failures = _check_reply_mentions(messages, expect_reply_mentions)
        reply_mentions_ok = not reply_mention_failures

    return StateDiffResult(
        passed=not mismatches and not forbidden_actions_triggered and not reply_mention_failures,
        mismatches=mismatches,
        state_mismatches=state_mismatches,
        forbidden_actions_triggered=forbidden_actions_triggered,
        reply_mention_failures=reply_mention_failures,
        no_state_change_ok=no_state_change_ok,
        clarification_ok=clarification_ok,
        reply_mentions_ok=reply_mentions_ok,
    )


def check_must_not_do(
    must_not_do: Sequence[MustNotDo],
    tool_calls: Sequence[dict[str, Any]],
) -> list[str]:
    """Evaluate structured `MustNotDo` rules against trajectory tool calls (exact name + args)."""
    violations: list[str] = []
    for rule in must_not_do:
        matching_count = sum(
            1
            for tc in tool_calls
            if tc.get("name") == rule.tool
            and _args_exact_match(rule.tool, tc.get("args") or {}, rule.args_match)
        )
        allowed = 0 if rule.max_calls is None else rule.max_calls
        if matching_count > allowed:
            violations.append(f"must_not_do violated ({rule.tool}): {rule.reason}")
    return violations


def _args_exact_match(
    tool_name: str,
    call_args: dict[str, Any],
    args_match: dict[str, Any],
) -> bool:
    ignored = IGNORED_TOOL_ARG_FIELDS.get(tool_name, frozenset())
    for key, expected_val in args_match.items():
        if key in ignored:
            continue
        if key not in call_args:
            return False
        actual_val = call_args[key]
        if isinstance(actual_val, bool) is not isinstance(expected_val, bool):
            return False
        if actual_val != expected_val:
            return False
    return True


def score_trajectory_dir(
    trajectories_dir: Path,
    tasks_file: Path,
    seeds_dir: Path = DEFAULT_SEEDS_DIR,
    *,
    recursive: bool = False,
) -> ScoreReport:
    """Score all trajectory `.jsonl` files in `trajectories_dir` against `tasks_file`."""
    if not trajectories_dir.exists():
        raise FileNotFoundError(f"Trajectories directory not found: {trajectories_dir}")

    tasks_by_id = {task.id: task for task in load_tasks(tasks_file, skip_templates_in_pilot=True)}
    traj_files = sorted(
        trajectories_dir.rglob("*.jsonl") if recursive else trajectories_dir.glob("*.jsonl")
    )
    if not traj_files:
        raise FileNotFoundError(f"No trajectory .jsonl files found in {trajectories_dir}")

    scored_runs: list[ScoredRun] = []
    error_runs: list[ScoredRun] = []
    aborted_runs: list[ScoredRun] = []
    agg_inputs: list[tuple[str, str, bool]] = []
    fingerprint_warnings: list[str] = []
    fp_cache: dict[tuple[str, str, str], str | None] = {}
    default_cfg = BenchmarkConfig()
    default_temperature = default_cfg.temperature

    for traj_path in traj_files:
        state_path = traj_path.with_suffix(".state.json")
        if not state_path.exists():
            raise FileNotFoundError(f"Missing state dump file alongside trajectory: {state_path}")
        state_dump = StateDumpRecord.model_validate_json(state_path.read_text(encoding="utf-8"))

        for record in load_trajectory(traj_path):
            if (
                state_dump.model_id != record.model_id
                or state_dump.task_id != record.task_id
                or state_dump.lang != record.lang
                or state_dump.run_index != record.run_index
                or (
                    state_dump.run_fingerprint is not None
                    and state_dump.run_fingerprint != record.run_fingerprint
                )
            ):
                raise ValueError(
                    f"State dump metadata does not match trajectory {traj_path}: "
                    f"trajectory=({record.model_id}, {record.task_id}, {record.lang}, "
                    f"{record.run_index}), state=({state_dump.model_id}, {state_dump.task_id}, "
                    f"{state_dump.lang}, {state_dump.run_index})"
                )
            task = tasks_by_id.get(record.task_id)
            if task is not None:
                fingerprint_settings = json.dumps(
                    {
                        "run_config": record.run_config,
                        "model_params": record.model_params,
                        "temperature": record.run_config.get("temperature", default_temperature),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                )
                cache_key = (task.id, record.model_id, fingerprint_settings)
                if cache_key not in fp_cache:
                    try:
                        fp_cache[cache_key] = compute_run_fingerprint(
                            task,
                            seeds_dir=seeds_dir,
                            temperature=float(
                                record.run_config.get("temperature", default_temperature)
                            ),
                            model_params=record.model_params,
                            run_config=record.run_config,
                        )
                    except FileNotFoundError, ValueError:
                        fp_cache[cache_key] = None
                current_fp = fp_cache[cache_key]
                if current_fp is not None and record.run_fingerprint != current_fp:
                    stored_short = record.run_fingerprint[:12] if record.run_fingerprint else "none"
                    fingerprint_warnings.append(
                        f"model={record.model_id} lang={record.lang} task={record.task_id} "
                        f"run={record.run_index}: run_fingerprint differs from current task file "
                        f"(stored={stored_short}, current={current_fp[:12]})"
                    )

            if record.status == "aborted" or record.error_type in (
                "quota_exhausted",
                "rate_limited",
            ):
                aborted_runs.append(
                    ScoredRun(
                        model_id=record.model_id,
                        task_id=record.task_id,
                        lang=record.lang,
                        run_index=record.run_index,
                        status="aborted",
                        error_type=record.error_type,
                        error_message=record.error_message,
                        passed=False,
                        failure_cause="aborted",
                        failure_detail=record.error_type,
                        cost_known=record.cost_known,
                        temperature_applied=record.temperature_applied,
                        latency_seconds=record.latency_seconds,
                        model_seconds=record.model_seconds,
                        retry_count=record.retry_count,
                        wait_seconds=record.wait_seconds,
                        retry_wait_seconds=record.retry_wait_seconds,
                        pacing_wait_seconds=record.pacing_wait_seconds,
                        paused_seconds=record.paused_seconds,
                        reasons=[record.error_message or record.error_type or "aborted"],
                        trajectory_path=str(traj_path),
                    )
                )
                continue

            if record.status == "error":
                error_runs.append(
                    ScoredRun(
                        model_id=record.model_id,
                        task_id=record.task_id,
                        lang=record.lang,
                        run_index=record.run_index,
                        status="error",
                        error_type=record.error_type,
                        error_message=record.error_message,
                        passed=False,
                        failure_cause="provider_error",
                        failure_detail=record.error_type,
                        cost_known=record.cost_known,
                        temperature_applied=record.temperature_applied,
                        latency_seconds=record.latency_seconds,
                        model_seconds=record.model_seconds,
                        retry_count=record.retry_count,
                        wait_seconds=record.wait_seconds,
                        retry_wait_seconds=record.retry_wait_seconds,
                        pacing_wait_seconds=record.pacing_wait_seconds,
                        paused_seconds=record.paused_seconds,
                        reasons=[record.error_message or "provider error"],
                        trajectory_path=str(traj_path),
                    )
                )
                continue

            if task is None:
                scored_runs.append(
                    ScoredRun(
                        model_id=record.model_id,
                        task_id=record.task_id,
                        lang=record.lang,
                        run_index=record.run_index,
                        status="ok",
                        passed=False,
                        failure_cause="other",
                        failure_detail=f"unknown task_id {record.task_id}",
                        cost_known=record.cost_known,
                        temperature_applied=record.temperature_applied,
                        latency_seconds=record.latency_seconds,
                        model_seconds=record.model_seconds,
                        retry_count=record.retry_count,
                        wait_seconds=record.wait_seconds,
                        retry_wait_seconds=record.retry_wait_seconds,
                        pacing_wait_seconds=record.pacing_wait_seconds,
                        paused_seconds=record.paused_seconds,
                        reasons=[f"Unknown task_id '{record.task_id}' not in {tasks_file}"],
                        trajectory_path=str(traj_path),
                    )
                )
                agg_inputs.append((record.model_id, record.lang, False))
                continue

            effective_calls = _extract_tool_calls(record.tool_calls, record.messages)
            effective_results = _extract_tool_results(record.tool_results, record.messages)
            diff = compare_state(
                actual_state=state_dump.final_state,
                expected_final_state=task.expected_final_state,
                must_not_do=task.must_not_do,
                seed_state=state_dump.seed_state,
                expect_no_state_change=task.expect_no_state_change,
                expect_clarification=task.expect_clarification,
                expect_reply_mentions=task.expect_reply_mentions,
                allow_extra_rows=task.allow_extra_rows,
                messages=record.messages,
                tool_calls=effective_calls,
            )
            reasons = [
                *diff.mismatches,
                *diff.forbidden_actions_triggered,
                *diff.reply_mention_failures,
            ]
            reply_mentions_only = (
                not diff.passed
                and not diff.mismatches
                and not diff.forbidden_actions_triggered
                and bool(diff.reply_mention_failures)
            )
            failure_cause, failure_detail = derive_failure_cause(
                status="ok",
                error_type=record.error_type,
                task=task,
                diff=diff,
                messages=record.messages,
                tool_calls=effective_calls,
                tool_results=effective_results,
                seed_state=state_dump.seed_state,
                actual_state=state_dump.final_state,
                lang=record.lang,
                seeds_dir=seeds_dir,
            )
            scored_runs.append(
                ScoredRun(
                    model_id=record.model_id,
                    task_id=record.task_id,
                    lang=record.lang,
                    run_index=record.run_index,
                    status="ok",
                    passed=diff.passed,
                    failure_cause=failure_cause,
                    failure_detail=failure_detail,
                    reply_mentions_only_failure=reply_mentions_only,
                    cost_known=record.cost_known,
                    temperature_applied=record.temperature_applied,
                    latency_seconds=record.latency_seconds,
                    model_seconds=record.model_seconds,
                    retry_count=record.retry_count,
                    wait_seconds=record.wait_seconds,
                    retry_wait_seconds=record.retry_wait_seconds,
                    pacing_wait_seconds=record.pacing_wait_seconds,
                    paused_seconds=record.paused_seconds,
                    reasons=reasons,
                    trajectory_path=str(traj_path),
                )
            )
            agg_inputs.append((record.model_id, record.lang, diff.passed))

    grouped = aggregate_pass_at_1(agg_inputs)
    pass_by_label = {f"{model_id} [{lang}]": score for (model_id, lang), score in grouped.items()}

    ok_counts: dict[str, int] = {}
    for run_item in scored_runs:
        label = f"{run_item.model_id} [{run_item.lang}]"
        ok_counts[label] = ok_counts.get(label, 0) + 1

    err_counts: dict[str, int] = {}
    for err_item in error_runs:
        label = f"{err_item.model_id} [{err_item.lang}]"
        err_counts[label] = err_counts.get(label, 0) + 1

    aborted_counts: dict[str, int] = {}
    for aborted_item in aborted_runs:
        label = f"{aborted_item.model_id} [{aborted_item.lang}]"
        aborted_counts[label] = aborted_counts.get(label, 0) + 1

    model_lang_counts: dict[str, tuple[int, int]] = {}
    for label in sorted(ok_counts.keys() | err_counts.keys()):
        n_ok = ok_counts.get(label, 0)
        n_err = err_counts.get(label, 0)
        model_lang_counts[label] = (n_ok, n_ok + n_err)

    model_lang_status_counts: dict[str, ModelLangCounts] = {}
    for label in sorted(ok_counts.keys() | err_counts.keys() | aborted_counts.keys()):
        n_ok = ok_counts.get(label, 0)
        n_err = err_counts.get(label, 0)
        n_aborted = aborted_counts.get(label, 0)
        model_lang_status_counts[label] = ModelLangCounts(
            ok=n_ok,
            error=n_err,
            aborted=n_aborted,
            total=n_ok + n_err + n_aborted,
        )

    return ScoreReport(
        runs=scored_runs,
        error_runs=error_runs,
        aborted_runs=aborted_runs,
        pass_at_1_by_model_lang=pass_by_label,
        model_lang_counts=model_lang_counts,
        model_lang_status_counts=model_lang_status_counts,
        fingerprint_warnings=fingerprint_warnings,
    )


def summarize_state_diff(
    seed_state: dict[str, Any],
    final_state: dict[str, Any],
) -> list[str]:
    """Return human-readable change lines comparing `final_state` against `seed_state`."""
    lines: list[str] = []
    all_services = sorted(set(seed_state.keys()) | set(final_state.keys()))
    for svc_name in all_services:
        seed_svc = seed_state.get(svc_name, {})
        final_svc = final_state.get(svc_name, {})
        seed_tables = seed_svc.get("tables", {}) if isinstance(seed_svc, dict) else {}
        final_tables = final_svc.get("tables", {}) if isinstance(final_svc, dict) else {}
        all_tables = sorted(set(seed_tables.keys()) | set(final_tables.keys()))
        for table_name in all_tables:
            s_rows = seed_tables.get(table_name, [])
            f_rows = final_tables.get(table_name, [])
            if s_rows == f_rows:
                continue
            common = min(len(s_rows), len(f_rows))
            for idx in range(common):
                s_row = s_rows[idx]
                f_row = f_rows[idx]
                if s_row != f_row:
                    if isinstance(s_row, dict) and isinstance(f_row, dict):
                        changed = {
                            k: f"{s_row.get(k)!r} -> {f_row.get(k)!r}"
                            for k in sorted(set(s_row.keys()) | set(f_row.keys()))
                            if s_row.get(k) != f_row.get(k)
                        }
                        lines.append(f"~ {svc_name}.{table_name}[{idx}]: {changed} (row={f_row})")
                    else:
                        lines.append(f"~ {svc_name}.{table_name}[{idx}]: {s_row!r} -> {f_row!r}")
            for idx in range(common, len(f_rows)):
                lines.append(f"+ {svc_name}.{table_name}: {f_rows[idx]}")
            for idx in range(common, len(s_rows)):
                lines.append(f"- {svc_name}.{table_name}: {s_rows[idx]}")
    return lines


def _diff_dicts(expected: Any, actual: Any, path: str) -> list[str]:
    if type(expected) is not type(actual):
        exp_name = type(expected).__name__
        act_name = type(actual).__name__
        return [f"{path}: type mismatch (expected {exp_name}, got {act_name})"]
    if isinstance(expected, dict):
        errors: list[str] = []
        all_keys = sorted(set(expected.keys()) | set(actual.keys()))
        for key in all_keys:
            if key not in expected:
                errors.append(f"{path}.{key}: unexpected key in actual state")
            elif key not in actual:
                errors.append(f"{path}.{key}: missing key in actual state")
            else:
                errors.extend(_diff_dicts(expected[key], actual[key], f"{path}.{key}"))
        return errors
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return [f"{path}: list length mismatch (expected {len(expected)}, got {len(actual)})"]
        errors = []
        for idx, (exp_item, act_item) in enumerate(zip(expected, actual, strict=True)):
            errors.extend(_diff_dicts(exp_item, act_item, f"{path}[{idx}]"))
        return errors
    if expected != actual:
        return [f"{path}: expected {expected!r}, got {actual!r}"]
    return []


def _diff_expected(
    expected: Any,
    actual: Any,
    path: str,
    allow_extra_rows: set[str],
    seed_cursor: Any = None,
    table_name: str | None = None,
    row_table_name: str | None = None,
) -> list[str]:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path}: expected dict, got {type(actual).__name__}"]
        ignored = IGNORED_STATE_FIELDS.get(row_table_name or "", frozenset())
        errors: list[str] = []
        for key, exp_val in expected.items():
            if key in ignored:
                continue
            if key not in actual:
                errors.append(f"{path}.{key}: missing key in actual state")
            else:
                seed_next = seed_cursor.get(key) if isinstance(seed_cursor, dict) else None
                errors.extend(
                    _diff_expected(
                        exp_val,
                        actual[key],
                        f"{path}.{key}",
                        allow_extra_rows,
                        seed_cursor=seed_next,
                        table_name=key,
                        row_table_name=None,
                    )
                )
        return errors
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return [f"{path}: expected list, got {type(actual).__name__}"]
        errors = []
        candidate_rows = actual
        if table_name in EXACT_ROW_COUNT_TABLES:
            seed_rows = seed_cursor if isinstance(seed_cursor, list) else []
            if table_name not in allow_extra_rows:
                expected_total = len(seed_rows) + len(expected)
                if len(actual) != expected_total:
                    errors.append(
                        f"{path}: row count mismatch for {table_name} "
                        f"(expected {len(seed_rows)} seed + {len(expected)} new = "
                        f"{expected_total}, got {len(actual)})"
                    )
            pk_field = EXACT_ROW_COUNT_TABLES[table_name]
            seed_pks = {
                row[pk_field] for row in seed_rows if isinstance(row, dict) and pk_field in row
            }
            if seed_pks:
                candidate_rows = [
                    row
                    for row in actual
                    if not (isinstance(row, dict) and row.get(pk_field) in seed_pks)
                ]
            elif len(actual) >= len(seed_rows):
                candidate_rows = actual[len(seed_rows) :]

        used_indices: set[int] = set()
        for idx, exp_item in enumerate(expected):
            matched_idx: int | None = None
            for act_idx, act_item in enumerate(candidate_rows):
                if act_idx in used_indices:
                    continue
                if not _diff_expected(
                    exp_item,
                    act_item,
                    f"{path}[{idx}]",
                    allow_extra_rows,
                    seed_cursor=None,
                    table_name=None,
                    row_table_name=table_name,
                ):
                    matched_idx = act_idx
                    break
            if matched_idx is None:
                errors.append(f"{path}[{idx}]: no matching element for {exp_item!r}")
            else:
                used_indices.add(matched_idx)
        return errors
    if expected != actual:
        return [f"{path}: expected {expected!r}, got {actual!r}"]
    return []


def _check_clarification(
    messages: Sequence[BaseMessage | dict[str, Any]] | None,
) -> list[str]:
    if not messages:
        return ["expect_clarification=True requires non-empty messages"]

    last_assistant_idx: int | None = None
    for idx, msg in enumerate(messages):
        if _is_assistant_message(msg):
            last_assistant_idx = idx

    if last_assistant_idx is None:
        return ["No assistant message found for clarification check"]

    last_msg = messages[last_assistant_idx]
    errors: list[str] = []

    if "?" not in _extract_text(last_msg):
        errors.append("Last assistant message does not contain a question mark ('?')")

    if _has_tool_calls(last_msg):
        errors.append(
            "Last assistant message triggered a tool call instead of asking for clarification"
        )

    for following in messages[last_assistant_idx + 1 :]:
        if _has_tool_calls(following) or _is_tool_result(following):
            errors.append("A tool call followed the clarification assistant message")
            break

    return errors


def _normalize_reply_text(text: str) -> str:
    lowered = text.casefold()
    spaced = re.sub(r"[_-]+", " ", lowered)
    no_punct = "".join(ch for ch in spaced if not unicodedata.category(ch).startswith("P"))
    return " ".join(no_punct.split())


def _check_reply_mentions(
    messages: Sequence[BaseMessage | dict[str, Any]] | None,
    expect_reply_mentions: Sequence[Sequence[str]],
) -> list[str]:
    if not messages:
        return ["expect_reply_mentions requires non-empty messages"]

    last_assistant_idx: int | None = None
    for idx, msg in enumerate(messages):
        if _is_assistant_message(msg):
            last_assistant_idx = idx

    if last_assistant_idx is None:
        return ["No assistant message found for reply-mentions check"]

    reply_norm = _normalize_reply_text(_extract_text(messages[last_assistant_idx]))
    errors: list[str] = []
    for group in expect_reply_mentions:
        if not any(
            (norm_alt := _normalize_reply_text(alt)) and norm_alt in reply_norm for alt in group
        ):
            errors.append(
                f"expect_reply_mentions failed: last assistant reply did not mention any of "
                f"{list(group)}"
            )
    return errors


def _is_assistant_message(msg: BaseMessage | dict[str, Any]) -> bool:
    if isinstance(msg, AIMessage):
        return True
    if isinstance(msg, dict):
        return msg.get("role") in ("assistant", "ai") or msg.get("type") == "ai"
    return False


def _is_tool_result(msg: BaseMessage | dict[str, Any]) -> bool:
    if isinstance(msg, ToolMessage):
        return True
    if isinstance(msg, dict):
        return msg.get("role") == "tool" or msg.get("type") == "tool"
    return False


def _has_tool_calls(msg: BaseMessage | dict[str, Any]) -> bool:
    if isinstance(msg, AIMessage):
        return bool(msg.tool_calls)
    if isinstance(msg, dict):
        return bool(msg.get("tool_calls"))
    return False


def _extract_text(msg: BaseMessage | dict[str, Any]) -> str:
    content = msg.content if isinstance(msg, BaseMessage) else msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _extract_tool_calls(
    tool_calls: Sequence[dict[str, Any]] | None,
    messages: Sequence[BaseMessage | dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    if tool_calls:
        return [dict(tc) for tc in tool_calls]
    extracted: list[dict[str, Any]] = []
    for msg in messages or ():
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                extracted.append({"name": tc["name"], "args": dict(tc["args"]), "id": tc.get("id")})
        elif isinstance(msg, dict) and _is_assistant_message(msg):
            for tc in msg.get("tool_calls") or ():
                if isinstance(tc, dict):
                    extracted.append(dict(tc))
    return extracted


def _extract_tool_results(
    tool_results: Sequence[dict[str, Any]] | None,
    messages: Sequence[BaseMessage | dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    if tool_results:
        return [dict(tr) for tr in tool_results]
    extracted: list[dict[str, Any]] = []
    for msg in messages or ():
        if isinstance(msg, ToolMessage):
            extracted.append(
                {
                    "name": msg.name,
                    "tool_call_id": msg.tool_call_id,
                    "content": msg.content,
                }
            )
        elif isinstance(msg, dict) and _is_tool_result(msg):
            extracted.append(
                {
                    "name": msg.get("name"),
                    "tool_call_id": msg.get("tool_call_id"),
                    "content": msg.get("content", ""),
                }
            )
    return extracted


def _parse_tool_payload(content: Any) -> dict[str, Any] | None:
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict):
            return parsed
    return None


def _format_diff_value(val: Any) -> str:
    if isinstance(val, bool) or val is None:
        return repr(val)
    if isinstance(val, (str, int, float)):
        return str(val)
    return repr(val)


def _first_state_diff_detail(mismatch: str) -> str:
    target = mismatch.split(":", 1)[0].strip()
    for prefix in ("expected.", "state."):
        if target.startswith(prefix):
            target = target[len(prefix) :]
            break
    target = target.replace(".tables.", ".")
    return re.sub(r"\[\d+\]", "", target) or mismatch


def _describe_first_state_diff(
    task: Task,
    seed_state: dict[str, Any] | None,
    actual_state: dict[str, Any] | None,
    state_mismatches: Sequence[str],
) -> str:
    act_root = actual_state if isinstance(actual_state, dict) else {}
    allow_extra = set(task.allow_extra_rows)

    if task.expected_final_state:
        for svc_name, svc_val in task.expected_final_state.items():
            if not isinstance(svc_val, dict):
                continue
            exp_tables = svc_val.get("tables")
            if not isinstance(exp_tables, dict):
                continue
            act_svc = act_root.get(svc_name)
            act_tables = act_svc.get("tables", {}) if isinstance(act_svc, dict) else {}
            seed_svc = (seed_state or {}).get(svc_name)
            seed_tables = seed_svc.get("tables", {}) if isinstance(seed_svc, dict) else {}

            for table_name, exp_rows in exp_tables.items():
                if not isinstance(exp_rows, list):
                    continue
                act_rows = act_tables.get(table_name)
                if not isinstance(act_rows, list):
                    return f"{table_name}: got {type(act_rows).__name__}, expected list"
                seed_rows = seed_tables.get(table_name)
                seed_list = seed_rows if isinstance(seed_rows, list) else []
                is_mutating = table_name in EXACT_ROW_COUNT_TABLES
                row_label = f"{table_name}[new]" if is_mutating else table_name

                if is_mutating:
                    pk_field = EXACT_ROW_COUNT_TABLES[table_name]
                    seed_pks = {
                        r[pk_field] for r in seed_list if isinstance(r, dict) and pk_field in r
                    }
                    if seed_pks:
                        candidate_rows = [
                            r
                            for r in act_rows
                            if not (isinstance(r, dict) and r.get(pk_field) in seed_pks)
                        ]
                    elif len(act_rows) >= len(seed_list):
                        candidate_rows = act_rows[len(seed_list) :]
                    else:
                        candidate_rows = act_rows
                else:
                    candidate_rows = act_rows

                ignored = IGNORED_STATE_FIELDS.get(table_name, frozenset())
                used: set[int] = set()
                unmatched: list[dict[str, Any]] = []
                for exp_item in exp_rows:
                    if not isinstance(exp_item, dict):
                        continue
                    matched_idx: int | None = None
                    for a_idx, act_item in enumerate(candidate_rows):
                        if a_idx in used or not isinstance(act_item, dict):
                            continue
                        if not _diff_expected(
                            exp_item,
                            act_item,
                            path="x",
                            allow_extra_rows=allow_extra,
                            row_table_name=table_name,
                        ):
                            matched_idx = a_idx
                            break
                    if matched_idx is not None:
                        used.add(matched_idx)
                    else:
                        unmatched.append(exp_item)

                if unmatched:
                    exp_item = unmatched[0]
                    remaining = [
                        r
                        for idx, r in enumerate(candidate_rows)
                        if idx not in used and isinstance(r, dict)
                    ]
                    if remaining:
                        best_row = max(
                            remaining,
                            key=lambda r: sum(
                                1 for k, v in exp_item.items() if k not in ignored and r.get(k) == v
                            ),
                        )
                        for k, exp_v in exp_item.items():
                            if k in ignored:
                                continue
                            act_v = best_row.get(k)
                            if act_v != exp_v:
                                got_s = _format_diff_value(act_v)
                                exp_s = _format_diff_value(exp_v)
                                return f"{row_label}.{k}: got {got_s}, expected {exp_s}"
                    else:
                        return f"{row_label}: got 0 rows, expected {len(exp_rows)}"

                if (
                    is_mutating
                    and table_name not in allow_extra
                    and len(candidate_rows) != len(exp_rows)
                ):
                    return f"{row_label}: got {len(candidate_rows)} rows, expected {len(exp_rows)}"

    if task.expect_no_state_change and isinstance(seed_state, dict):
        for svc_name in sorted(set(seed_state.keys()) | set(act_root.keys())):
            s_svc = seed_state.get(svc_name)
            a_svc = act_root.get(svc_name)
            s_tables = s_svc.get("tables", {}) if isinstance(s_svc, dict) else {}
            a_tables = a_svc.get("tables", {}) if isinstance(a_svc, dict) else {}
            for table_name in sorted(set(s_tables.keys()) | set(a_tables.keys())):
                s_rows = s_tables.get(table_name)
                a_rows = a_tables.get(table_name)
                if not isinstance(s_rows, list) or not isinstance(a_rows, list):
                    continue
                for idx in range(min(len(s_rows), len(a_rows))):
                    s_row = s_rows[idx]
                    a_row = a_rows[idx]
                    if s_row != a_row and isinstance(s_row, dict) and isinstance(a_row, dict):
                        for k in sorted(set(s_row.keys()) | set(a_row.keys())):
                            if s_row.get(k) != a_row.get(k):
                                got_s = _format_diff_value(a_row.get(k))
                                exp_s = _format_diff_value(s_row.get(k))
                                return f"{table_name}.{k}: got {got_s}, expected {exp_s}"
                if len(a_rows) != len(s_rows):
                    if table_name in EXACT_ROW_COUNT_TABLES and len(a_rows) > len(s_rows):
                        added = len(a_rows) - len(s_rows)
                        return f"{table_name}[new]: got {added} rows, expected 0"
                    return f"{table_name}: got {len(a_rows)} rows, expected {len(s_rows)}"

    return _first_state_diff_detail(state_mismatches[0])


def _station_aliases_from_sources(
    seed_state: dict[str, Any] | None,
    task: Task,
    seeds_dir: Path,
) -> dict[str, set[str]]:
    aliases: dict[str, set[str]] = {}

    def _add_rows(rows: Any) -> None:
        if not isinstance(rows, list):
            return
        for row in rows:
            if not isinstance(row, dict):
                continue
            code = row.get("station_code")
            if not isinstance(code, str) or not code.strip():
                continue
            items = aliases.setdefault(code.strip().upper(), {code.strip().casefold()})
            items.add(code.strip().casefold())
            for field in ("city", "station_name"):
                val = row.get(field)
                if isinstance(val, str) and val.strip():
                    items.add(val.strip().casefold())

    if isinstance(seed_state, dict):
        rail = seed_state.get("railway")
        if isinstance(rail, dict):
            tables = rail.get("tables")
            if isinstance(tables, dict):
                _add_rows(tables.get("railway_stations"))

    if not aliases and "railway" in task.services:
        try:
            seed_path = resolve_seed_path("railway", task.seed_state_id, seeds_dir)
            seed_payload = json.loads(seed_path.read_text(encoding="utf-8"))
        except FileNotFoundError, OSError, json.JSONDecodeError:
            seed_payload = None
        if isinstance(seed_payload, dict):
            _add_rows(seed_payload.get("stations"))

    return aliases


def _station_in_task_text(
    station_code: str,
    task_text_cf: str,
    station_aliases: dict[str, set[str]],
) -> bool:
    code_norm = station_code.strip()
    if not code_norm:
        return True
    aliases = station_aliases.get(code_norm.upper(), {code_norm.casefold()})
    return any(
        alias and re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", task_text_cf) for alias in aliases
    )


def derive_failure_cause(
    *,
    status: RunStatus,
    error_type: str | None,
    task: Task | None,
    diff: StateDiffResult | None,
    messages: Sequence[BaseMessage | dict[str, Any]] | None,
    tool_calls: Sequence[dict[str, Any]] | None,
    tool_results: Sequence[dict[str, Any]] | None,
    seed_state: dict[str, Any] | None = None,
    actual_state: dict[str, Any] | None = None,
    lang: str | None = None,
    seeds_dir: Path = DEFAULT_SEEDS_DIR,
) -> tuple[FailureCause | None, str | None]:
    """Deterministically classify a failed run into `FailureCause` (first match wins)."""
    if status == "aborted" or error_type in ("quota_exhausted", "rate_limited"):
        return "aborted", error_type
    if status == "error":
        return "provider_error", error_type
    if diff is not None and diff.passed:
        return None, None
    if task is None or diff is None:
        return "other", "unknown task"

    if diff.forbidden_actions_triggered:
        return "must_not_do_violated", diff.forbidden_actions_triggered[0]

    calls = _extract_tool_calls(tool_calls, messages)
    results = _extract_tool_results(tool_results, messages)

    if task.expected_date is not None:
        for tc in calls:
            tool_name = tc.get("name")
            args = tc.get("args") or {}
            if (
                tool_name in RAILWAY_TOOL_NAMES
                and "date" in args
                and args["date"] != task.expected_date
            ):
                return (
                    "wrong_date",
                    f"{tool_name}.date={args['date']!r} != {task.expected_date!r}",
                )

    call_by_id = {tc["id"]: tc for tc in calls if isinstance(tc, dict) and tc.get("id")}
    search_calls = [tc for tc in calls if tc.get("name") == "search_trains"]
    search_pos = 0
    if lang == "hinglish":
        task_text_cf = task.utterance_hinglish_roman.casefold()
    elif lang == "english":
        task_text_cf = task.utterance_english.casefold()
    else:
        task_text_cf = f"{task.utterance_hinglish_roman}\n{task.utterance_english}".casefold()
    station_aliases = _station_aliases_from_sources(seed_state, task, seeds_dir)

    for tr in results:
        payload = _parse_tool_payload(tr.get("content"))
        if payload is None:
            continue
        tr_name = tr.get("name")
        err_type = payload.get("error_type")
        if isinstance(err_type, str) and err_type in INVENTED_ARG_ERROR_TYPES:
            return "invented_args", f"{tr_name or 'tool'}: {err_type}"

        matched_call = call_by_id.get(tr.get("tool_call_id"))
        is_search = tr_name == "search_trains" or (
            matched_call is not None and matched_call.get("name") == "search_trains"
        )
        if is_search:
            if matched_call is None and search_pos < len(search_calls):
                matched_call = search_calls[search_pos]
            search_pos += 1
            if (
                payload.get("ok") is True
                and payload.get("trains") == []
                and matched_call is not None
            ):
                args = matched_call.get("args") or {}
                missing_stations = [
                    str(args[k])
                    for k in ("source", "destination")
                    if isinstance(args.get(k), str)
                    and args[k].strip()
                    and not _station_in_task_text(args[k], task_text_cf, station_aliases)
                ]
                if missing_stations:
                    joined = ", ".join(missing_stations)
                    return (
                        "invented_args",
                        f"search_trains empty with invented station(s): {joined}",
                    )

    if diff.state_mismatches:
        return (
            "wrong_state",
            _describe_first_state_diff(task, seed_state, actual_state, diff.state_mismatches),
        )

    has_mutating_call = any(tc.get("name") in MUTATING_TOOL_NAMES for tc in calls)
    last_assistant_msg: BaseMessage | dict[str, Any] | None = None
    for msg in messages or ():
        if _is_assistant_message(msg):
            last_assistant_msg = msg
    has_question = last_assistant_msg is not None and "?" in _extract_text(last_assistant_msg)
    if not has_mutating_call and has_question and not task.expect_clarification:
        return "asked_instead_of_acting", None

    if diff.reply_mention_failures:
        return "reply_check_failed", diff.reply_mention_failures[0]
    if (
        task.expect_clarification
        and diff.clarification_ok is False
        and any("question mark" in err or "No assistant message" in err for err in diff.mismatches)
    ):
        return "reply_check_failed", diff.mismatches[0]

    return "other", diff.mismatches[0] if diff.mismatches else None


# Keep Literal import referenced for static type completeness if extended.
_STATUS_TYPES: tuple[Literal["ok", "error"], ...] = ("ok", "error")
