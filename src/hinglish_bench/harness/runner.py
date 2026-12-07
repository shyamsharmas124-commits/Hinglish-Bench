"""Benchmark runner executing tasks against SQLite mock services and writing trajectories."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from hinglish_bench.config import BenchmarkConfig
from hinglish_bench.harness.fingerprint import compute_run_fingerprint, resolve_seed_path
from hinglish_bench.harness.graph import (
    AgentState,
    RequestPacer,
    build_agent_graph,
    build_system_prompt,
)
from hinglish_bench.harness.models import (
    cost_note_for_model,
    create_chat_model,
    estimate_cost_usd,
    is_temperature_rejection,
)
from hinglish_bench.harness.trajectory import (
    Language,
    StateDumpRecord,
    TrajectoryRecord,
    load_trajectory,
    write_state_dump,
    write_trajectory,
)
from hinglish_bench.scoring.state_diff import ScoredRun, compare_state
from hinglish_bench.services.base import MockService
from hinglish_bench.services.railway.db import RailwayService
from hinglish_bench.services.upi.db import UpiService
from hinglish_bench.tasks.loader import load_tasks
from hinglish_bench.tasks.schema import MUTATING_TOOL_NAMES, ServiceName, Task

ModelFactory = Callable[[str, BenchmarkConfig], BaseChatModel]


def _sanitize_model_id(model_name: str) -> str:
    return model_name.replace("/", "__").replace(":", "_").replace(" ", "_")


def _has_matching_ok_trajectory(traj_path: Path, expected_fingerprint: str) -> bool:
    """Return True when `traj_path` has `status='ok'` and matches `expected_fingerprint`."""
    if not traj_path.exists():
        return False
    try:
        records = load_trajectory(traj_path)
    except OSError, ValueError:
        return False
    return (
        bool(records)
        and records[-1].status == "ok"
        and records[-1].run_fingerprint == expected_fingerprint
    )


def _create_services(
    task: Task,
    db_dir: Path,
    seeds_dir: Path,
) -> dict[str, MockService]:
    factories: dict[ServiceName, type[MockService]] = {
        "upi": UpiService,
        "railway": RailwayService,
    }
    services: dict[str, MockService] = {}
    for service_name in task.services:
        svc = factories[service_name](db_path=db_dir / f"{service_name}.sqlite")
        seed_path = resolve_seed_path(service_name, task.seed_state_id, seeds_dir)
        svc.reset_from_seed(seed_path)
        services[service_name] = svc
    return services


def _serialize_message(msg: BaseMessage) -> dict[str, Any]:
    data: dict[str, Any] = {
        "type": msg.type,
        "content": msg.content,
    }
    if isinstance(msg, AIMessage) and msg.tool_calls:
        data["tool_calls"] = [dict(tc) for tc in msg.tool_calls]
    if isinstance(msg, ToolMessage):
        data["name"] = msg.name
        data["tool_call_id"] = msg.tool_call_id
    return data


def _extract_trajectory_details(
    messages: list[BaseMessage],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int, int]:
    tool_calls: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0

    for msg in messages:
        if isinstance(msg, AIMessage):
            for tc in msg.tool_calls:
                tool_calls.append(
                    {
                        "name": tc["name"],
                        "args": dict(tc["args"]),
                        "id": tc.get("id"),
                    }
                )
            usage = getattr(msg, "usage_metadata", None)
            if isinstance(usage, dict):
                in_tok = int(usage.get("input_tokens", 0) or 0)
                out_tok = int(usage.get("output_tokens", 0) or 0)
                tot_tok = int(usage.get("total_tokens", in_tok + out_tok) or (in_tok + out_tok))
                input_tokens += in_tok
                output_tokens += out_tok
                total_tokens += tot_tok
        elif isinstance(msg, ToolMessage):
            tool_results.append(
                {
                    "name": msg.name,
                    "tool_call_id": msg.tool_call_id,
                    "content": msg.content,
                }
            )

    return tool_calls, tool_results, input_tokens, output_tokens, total_tokens


def run_benchmark(
    *,
    task_file: Path,
    model_name: str,
    runs: int = 1,
    lang: Language = "hinglish",
    output_dir: Path = Path("runs"),
    seeds_dir: Path = Path("data/seeds"),
    config: BenchmarkConfig | None = None,
    model_factory: ModelFactory | None = None,
    status_callback: Callable[[str], None] | None = None,
    skip_existing: bool = False,
    pacer: RequestPacer | None = None,
) -> list[Path]:
    """Run all tasks in `task_file` and write one trajectory JSONL + state dump per run."""
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")

    cfg = config or BenchmarkConfig.from_env()
    tasks = load_tasks(task_file)
    factory = model_factory or create_chat_model
    initial_temp_applied = True
    try:
        model = factory(model_name, cfg)
    except Exception as exc:
        if model_factory is None and is_temperature_rejection(exc):
            model = create_chat_model(model_name, cfg, include_temperature=False)
            initial_temp_applied = False
        else:
            raise
    safe_model = _sanitize_model_id(model_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    written_paths: list[Path] = []
    cumulative_cost = 0.0
    consecutive_errors = 0
    circuit_broken = False
    emit = status_callback or print
    model_params = cfg.extra_params_for_model(model_name)
    cost_note = cost_note_for_model(model_name)
    active_pacer = (
        pacer
        if pacer is not None
        else RequestPacer(max_requests_per_minute=cfg.max_requests_per_minute)
    )

    for task in tasks:
        utterance = task.utterance_hinglish_roman if lang == "hinglish" else task.utterance_english
        task_fingerprint = compute_run_fingerprint(
            task,
            seeds_dir=seeds_dir,
            temperature=cfg.temperature,
            model_params=model_params,
        )
        for run_index in range(runs):
            stem = f"{safe_model}__{task.id}__{lang}__run{run_index}"
            traj_path = output_dir / f"{stem}.jsonl"
            state_path = output_dir / f"{stem}.state.json"

            if skip_existing and _has_matching_ok_trajectory(traj_path, task_fingerprint):
                emit(f"Skipping existing ok trajectory: {traj_path}")
                continue

            if cumulative_cost > cfg.budget_cap_usd:
                raise RuntimeError(
                    f"Budget cap exceeded (${cumulative_cost:.4f} > ${cfg.budget_cap_usd:.4f})"
                )

            if circuit_broken:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    services = _create_services(task, Path(tmp_dir), seeds_dir)
                    try:
                        seed_state = {name: svc.dump_state() for name, svc in services.items()}
                        aborted_sys_prompt = build_system_prompt(
                            next(iter(services.values())).clock
                        )
                    finally:
                        for svc in services.values():
                            svc.dispose()
                aborted_cost, cost_known = estimate_cost_usd(model_name, 0, 0)
                record = TrajectoryRecord(
                    model_id=model_name,
                    task_id=task.id,
                    lang=lang,
                    run_index=run_index,
                    run_fingerprint=task_fingerprint,
                    status="aborted",
                    error_type="circuit_breaker",
                    error_message="aborted: circuit breaker",
                    messages=[
                        _serialize_message(SystemMessage(content=aborted_sys_prompt)),
                        _serialize_message(HumanMessage(content=utterance)),
                    ],
                    cost_usd=aborted_cost,
                    cost_known=cost_known,
                    cost_note=cost_note,
                    model_params=model_params,
                    temperature_applied=initial_temp_applied,
                    terminated_reason="circuit_breaker",
                )
                state_record = StateDumpRecord(
                    model_id=model_name,
                    task_id=task.id,
                    lang=lang,
                    run_index=run_index,
                    seed_state=seed_state,
                    final_state=seed_state,
                )
                write_trajectory(record, traj_path, overwrite=True)
                write_state_dump(state_record, state_path)
                written_paths.append(traj_path)
                continue

            with tempfile.TemporaryDirectory() as tmp_dir:
                services = _create_services(task, Path(tmp_dir), seeds_dir)
                try:
                    seed_state = {name: svc.dump_state() for name, svc in services.items()}
                    tools: list[BaseTool] = []
                    for svc in services.values():
                        tools.extend(svc.get_tools())
                    primary_clock = next(iter(services.values())).clock
                    system_prompt = build_system_prompt(primary_clock)
                    graph = build_agent_graph(
                        model=model,
                        tools=tools,
                        clock=primary_clock,
                        max_steps=cfg.max_steps,
                        max_retries=cfg.max_retries,
                        retry_base_wait_seconds=cfg.retry_base_wait_seconds,
                        rate_limit_max_retries=cfg.rate_limit_max_retries,
                        rate_limit_base_wait_seconds=cfg.rate_limit_base_wait_seconds,
                        rate_limit_max_wait_seconds=cfg.rate_limit_max_wait_seconds,
                        max_requests_per_minute=cfg.max_requests_per_minute,
                        pacer=active_pacer,
                    )

                    start = time.perf_counter()
                    final_graph_state = graph.invoke(
                        AgentState(
                            messages=[
                                SystemMessage(content=system_prompt),
                                HumanMessage(content=utterance),
                            ],
                            step_count=0,
                            max_steps=cfg.max_steps,
                            temperature_applied=initial_temp_applied,
                            terminated_reason=None,
                        )
                    )
                    latency = time.perf_counter() - start

                    messages: list[BaseMessage] = list(final_graph_state["messages"])
                    tool_calls, tool_results, in_tok, out_tok, tot_tok = (
                        _extract_trajectory_details(messages)
                    )
                    cost_usd, cost_known = estimate_cost_usd(model_name, in_tok, out_tok)
                    if cost_usd is not None:
                        cumulative_cost += cost_usd
                    temp_applied = bool(final_graph_state.get("temperature_applied", True))
                    run_status = final_graph_state.get("status", "ok")
                    err_type = final_graph_state.get("error_type")
                    err_msg = final_graph_state.get("error_message")
                    model_calls = list(final_graph_state.get("model_calls", []))
                    model_seconds = float(final_graph_state.get("model_seconds", 0.0))
                    retry_count = int(final_graph_state.get("retry_count", 0))
                    wait_seconds = float(final_graph_state.get("wait_seconds", 0.0))

                    final_state = {name: svc.dump_state() for name, svc in services.items()}
                finally:
                    for svc in services.values():
                        svc.dispose()

            record = TrajectoryRecord(
                model_id=model_name,
                task_id=task.id,
                lang=lang,
                run_index=run_index,
                run_fingerprint=task_fingerprint,
                status=run_status,
                error_type=err_type,
                error_message=err_msg,
                messages=[_serialize_message(m) for m in messages],
                tool_calls=tool_calls,
                tool_results=tool_results,
                model_calls=model_calls,
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
                latency_seconds=round(latency, 4),
                model_seconds=round(model_seconds, 4),
                retry_count=retry_count,
                wait_seconds=round(wait_seconds, 4),
                cost_usd=cost_usd,
                cost_known=cost_known,
                cost_note=cost_note,
                model_params=model_params,
                temperature_applied=temp_applied,
                terminated_reason=final_graph_state.get("terminated_reason"),
            )
            state_record = StateDumpRecord(
                model_id=model_name,
                task_id=task.id,
                lang=lang,
                run_index=run_index,
                seed_state=seed_state,
                final_state=final_state,
            )

            write_trajectory(record, traj_path, overwrite=True)
            write_state_dump(state_record, state_path)
            written_paths.append(traj_path)

            if err_type == "quota_exhausted" and not circuit_broken:
                circuit_broken = True
                emit(
                    f"Circuit breaker tripped immediately for model={model_name} "
                    "due to quota_exhausted; aborting remaining runs."
                )
            elif run_status == "error" or err_type == "rate_limited":
                consecutive_errors += 1
                if consecutive_errors >= cfg.circuit_breaker_threshold and not circuit_broken:
                    circuit_broken = True
                    emit(
                        f"Circuit breaker tripped for model={model_name} after "
                        f"{consecutive_errors} consecutive provider errors; "
                        "aborting remaining runs."
                    )
            elif run_status == "ok":
                consecutive_errors = 0

    return written_paths


def replay_gold_tasks(
    task_file: Path,
    seeds_dir: Path = Path("data/seeds"),
) -> list[ScoredRun]:
    """Execute `gold_tool_calls` against reset services and score every replayable task."""
    tasks = load_tasks(task_file, skip_templates_in_pilot=True)
    results: list[ScoredRun] = []

    for task in tasks:
        if task.expect_no_state_change or task.expect_clarification:
            consistency_errors = _check_flag_consistency(task)
            results.append(
                ScoredRun(
                    model_id="gold",
                    task_id=task.id,
                    lang="gold",
                    run_index=0,
                    passed=not consistency_errors,
                    reasons=consistency_errors
                    or ["skipped replay (flag-only task); schema flags consistent"],
                    trajectory_path=str(task_file),
                )
            )
            continue

        with tempfile.TemporaryDirectory() as tmp_dir:
            services = _create_services(task, Path(tmp_dir), seeds_dir)
            try:
                seed_state = {name: svc.dump_state() for name, svc in services.items()}
                tools_map: dict[str, BaseTool] = {}
                for svc in services.values():
                    for tool in svc.get_tools():
                        tools_map[tool.name] = tool

                messages: list[BaseMessage] = [HumanMessage(content=task.utterance_hinglish_roman)]
                recorded_tool_calls: list[dict[str, Any]] = []
                exec_errors: list[str] = []

                for idx, gold_call in enumerate(task.gold_tool_calls):
                    call_id = f"gold-{idx + 1}"
                    tool = tools_map.get(gold_call.tool)
                    if tool is None:
                        exec_errors.append(
                            f"Gold tool '{gold_call.tool}' not available in services "
                            f"{task.services}"
                        )
                        break

                    args_copy = dict(gold_call.args)
                    messages.append(
                        AIMessage(
                            content="",
                            tool_calls=[{"name": gold_call.tool, "args": args_copy, "id": call_id}],
                        )
                    )
                    recorded_tool_calls.append(
                        {"name": gold_call.tool, "args": args_copy, "id": call_id}
                    )

                    try:
                        out = tool.invoke(args_copy)
                    except Exception as exc:  # noqa: BLE001
                        exec_errors.append(
                            f"Gold tool '{gold_call.tool}' raised {type(exc).__name__}: {exc}"
                        )
                        break

                    content = out.model_dump_json() if isinstance(out, BaseModel) else str(out)
                    messages.append(
                        ToolMessage(content=content, name=gold_call.tool, tool_call_id=call_id)
                    )

                final_state = {name: svc.dump_state() for name, svc in services.items()}
            finally:
                for svc in services.values():
                    svc.dispose()

        if exec_errors:
            results.append(
                ScoredRun(
                    model_id="gold",
                    task_id=task.id,
                    lang="gold",
                    run_index=0,
                    passed=False,
                    reasons=exec_errors,
                    trajectory_path=str(task_file),
                )
            )
            continue

        record = TrajectoryRecord(
            model_id="gold",
            task_id=task.id,
            lang="hinglish",
            run_index=0,
            messages=[_serialize_message(m) for m in messages],
            tool_calls=recorded_tool_calls,
            terminated_reason="completed",
        )
        diff = compare_state(
            actual_state=final_state,
            expected_final_state=task.expected_final_state,
            must_not_do=task.must_not_do,
            seed_state=seed_state,
            expect_no_state_change=task.expect_no_state_change,
            expect_clarification=task.expect_clarification,
            allow_extra_rows=task.allow_extra_rows,
            messages=record.messages,
            tool_calls=record.tool_calls,
        )
        reasons = [*diff.mismatches, *diff.forbidden_actions_triggered]
        results.append(
            ScoredRun(
                model_id="gold",
                task_id=task.id,
                lang="gold",
                run_index=0,
                passed=diff.passed,
                reasons=reasons,
                trajectory_path=str(task_file),
            )
        )

    return results


def _check_flag_consistency(task: Task) -> list[str]:
    errors: list[str] = []
    if task.expect_clarification and any(
        gc.tool in MUTATING_TOOL_NAMES for gc in task.gold_tool_calls
    ):
        errors.append(
            "expect_clarification=True tasks must not have mutating tools in gold_tool_calls"
        )
    if task.expect_no_state_change and task.expected_final_state:
        errors.append("expect_no_state_change=True tasks must have empty expected_final_state")
    return errors
