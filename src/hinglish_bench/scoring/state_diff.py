"""Compare final service SQLite state, clarification, and MustNotDo trajectory rules."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import BaseModel, Field

from hinglish_bench.config import BenchmarkConfig
from hinglish_bench.harness.fingerprint import DEFAULT_SEEDS_DIR, compute_run_fingerprint
from hinglish_bench.harness.trajectory import RunStatus, StateDumpRecord, load_trajectory
from hinglish_bench.scoring.metrics import aggregate_pass_at_1
from hinglish_bench.tasks.loader import load_tasks
from hinglish_bench.tasks.schema import MustNotDo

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
    reply_mentions_only_failure: bool = False
    cost_known: bool = True
    temperature_applied: bool = True
    latency_seconds: float = 0.0
    model_seconds: float = 0.0
    retry_count: int = 0
    wait_seconds: float = 0.0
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
    forbidden_actions_triggered = check_must_not_do(must_not_do or [], tool_calls or [])
    reply_mention_failures: list[str] = []
    no_state_change_ok: bool | None = None
    clarification_ok: bool | None = None
    reply_mentions_ok: bool | None = None

    if expect_no_state_change:
        if seed_state is None:
            no_state_change_ok = False
            mismatches.append("seed_state is required when expect_no_state_change=True")
        else:
            state_diffs = _diff_dicts(seed_state, actual_state, path="state")
            no_state_change_ok = not state_diffs
            mismatches.extend(state_diffs)

    if expected_final_state:
        mismatches.extend(
            _diff_expected(
                expected_final_state,
                actual_state,
                path="expected",
                allow_extra_rows=set(allow_extra_rows or ()),
                seed_cursor=seed_state,
                table_name=None,
                row_table_name=None,
            )
        )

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
) -> ScoreReport:
    """Score all trajectory `.jsonl` files in `trajectories_dir` against `tasks_file`."""
    if not trajectories_dir.exists():
        raise FileNotFoundError(f"Trajectories directory not found: {trajectories_dir}")

    tasks_by_id = {task.id: task for task in load_tasks(tasks_file)}
    traj_files = sorted(trajectories_dir.glob("*.jsonl"))
    if not traj_files:
        raise FileNotFoundError(f"No trajectory .jsonl files found in {trajectories_dir}")

    scored_runs: list[ScoredRun] = []
    error_runs: list[ScoredRun] = []
    aborted_runs: list[ScoredRun] = []
    agg_inputs: list[tuple[str, str, bool]] = []
    fingerprint_warnings: list[str] = []
    fp_cache: dict[tuple[str, str], str | None] = {}
    default_cfg = BenchmarkConfig()
    default_temperature = default_cfg.temperature

    for traj_path in traj_files:
        state_path = traj_path.with_suffix(".state.json")
        if not state_path.exists():
            raise FileNotFoundError(f"Missing state dump file alongside trajectory: {state_path}")
        state_dump = StateDumpRecord.model_validate_json(state_path.read_text(encoding="utf-8"))

        for record in load_trajectory(traj_path):
            task = tasks_by_id.get(record.task_id)
            if task is not None:
                cache_key = (task.id, record.model_id)
                if cache_key not in fp_cache:
                    try:
                        fp_cache[cache_key] = compute_run_fingerprint(
                            task,
                            seeds_dir=seeds_dir,
                            temperature=default_temperature,
                            model_params=default_cfg.extra_params_for_model(record.model_id),
                        )
                    except FileNotFoundError:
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
                        cost_known=record.cost_known,
                        temperature_applied=record.temperature_applied,
                        latency_seconds=record.latency_seconds,
                        model_seconds=record.model_seconds,
                        retry_count=record.retry_count,
                        wait_seconds=record.wait_seconds,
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
                        cost_known=record.cost_known,
                        temperature_applied=record.temperature_applied,
                        latency_seconds=record.latency_seconds,
                        model_seconds=record.model_seconds,
                        retry_count=record.retry_count,
                        wait_seconds=record.wait_seconds,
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
                        cost_known=record.cost_known,
                        temperature_applied=record.temperature_applied,
                        latency_seconds=record.latency_seconds,
                        model_seconds=record.model_seconds,
                        retry_count=record.retry_count,
                        wait_seconds=record.wait_seconds,
                        reasons=[f"Unknown task_id '{record.task_id}' not in {tasks_file}"],
                        trajectory_path=str(traj_path),
                    )
                )
                agg_inputs.append((record.model_id, record.lang, False))
                continue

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
                tool_calls=record.tool_calls,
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
            scored_runs.append(
                ScoredRun(
                    model_id=record.model_id,
                    task_id=record.task_id,
                    lang=record.lang,
                    run_index=record.run_index,
                    status="ok",
                    passed=diff.passed,
                    reply_mentions_only_failure=reply_mentions_only,
                    cost_known=record.cost_known,
                    temperature_applied=record.temperature_applied,
                    latency_seconds=record.latency_seconds,
                    model_seconds=record.model_seconds,
                    retry_count=record.retry_count,
                    wait_seconds=record.wait_seconds,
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


# Keep Literal import referenced for static type completeness if extended.
_STATUS_TYPES: tuple[Literal["ok", "error"], ...] = ("ok", "error")
