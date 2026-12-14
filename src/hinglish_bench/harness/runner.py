"""Benchmark runner executing tasks against SQLite mock services and writing trajectories."""

from __future__ import annotations

import hashlib
import re
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from hinglish_bench import __version__
from hinglish_bench.config import BenchmarkConfig
from hinglish_bench.harness.control import RunControl
from hinglish_bench.harness.fingerprint import (
    compute_run_fingerprint,
    compute_source_hash,
    resolve_seed_path,
)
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
from hinglish_bench.tasks.loader import load_tasks, validate_tasks_file
from hinglish_bench.tasks.schema import MUTATING_TOOL_NAMES, ServiceName, Task

ModelFactory = Callable[[str, BenchmarkConfig], BaseChatModel]
ProgressCallback = Callable[[dict[str, Any]], None]


def _sanitize_model_id(model_name: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("._-")[:72] or "model"
    needs_disambiguation = readable != model_name or "__" in model_name
    if not needs_disambiguation:
        return readable
    suffix = hashlib.sha256(model_name.encode("utf-8")).hexdigest()[:12]
    return f"{readable}__{suffix}"


def _has_matching_ok_trajectory(
    traj_path: Path,
    expected_fingerprint: str,
    *,
    model_name: str,
    task_id: str,
    lang: Language,
    run_index: int,
) -> bool:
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
        and records[-1].model_id == model_name
        and records[-1].task_id == task_id
        and records[-1].lang == lang
        and records[-1].run_index == run_index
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
        seed_path = resolve_seed_path(
            service_name, task.seed_id_for_service(service_name), seeds_dir
        )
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
    progress_callback: ProgressCallback | None = None,
    control: RunControl | None = None,
    task_ids: Sequence[str] | None = None,
) -> list[Path]:
    """Run all tasks in `task_file` and write one trajectory JSONL + state dump per run."""
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")

    cfg = config or BenchmarkConfig.from_env()
    tasks = load_tasks(task_file, skip_templates_in_pilot=True)
    if any(task.id.startswith("tmpl-") for task in tasks):
        raise ValueError("Datasets containing template examples are not runnable")
    validation_count, validation_errors = validate_tasks_file(task_file, seeds_dir=seeds_dir)
    if validation_errors:
        raise ValueError("Task preflight failed:\n" + "\n".join(validation_errors))
    if validation_count != len(tasks):
        raise ValueError(
            f"Task preflight count mismatch: loaded {len(tasks)}, validated {validation_count}"
        )
    if task_ids is not None:
        wanted = {item.strip() for item in task_ids if item.strip()}
        tasks = [task for task in tasks if task.id in wanted]
        if not tasks:
            raise ValueError("No matching tasks found for requested task_ids")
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
    model_params = _redact_public_value(cfg.extra_params_for_model(model_name))
    run_config = _public_run_config(model_name, cfg)
    cost_note = cost_note_for_model(model_name)
    active_pacer = (
        pacer
        if pacer is not None
        else RequestPacer(max_requests_per_minute=cfg.max_requests_per_minute)
    )

    completed_items = 0
    planned_items = len(tasks) * runs
    budget_exceeded = False
    for task_index, task in enumerate(tasks, start=1):
        if budget_exceeded:
            break
        if control is not None and not control.checkpoint():
            emit("Run cancelled; remaining tasks were not started.")
            break
        utterances = [
            task.utterance_hinglish_roman if lang == "hinglish" else task.utterance_english
        ]
        utterances.extend(
            turn.utterance_hinglish_roman if lang == "hinglish" else turn.utterance_english
            for turn in task.follow_up_turns
        )
        task_fingerprint = compute_run_fingerprint(
            task,
            seeds_dir=seeds_dir,
            temperature=cfg.temperature,
            model_params=model_params,
            run_config=run_config,
        )
        for run_index in range(runs):
            if budget_exceeded:
                break
            if control is not None and not control.checkpoint():
                emit("Run cancelled; remaining runs were not started.")
                break
            completed_items += 1
            progress_event = {
                "event": "run_started",
                "completed": completed_items - 1,
                "total": planned_items,
                "task_index": task_index,
                "task_count": len(tasks),
                "task_id": task.id,
                "run_index": run_index,
                "model_id": model_name,
                "lang": lang,
            }
            if progress_callback is not None:
                progress_callback(progress_event)
            stem = f"{safe_model}__{task.id}__{lang}__run{run_index}"
            traj_path = output_dir / f"{stem}.jsonl"
            state_path = output_dir / f"{stem}.state.json"
            if not traj_path.resolve().is_relative_to(output_dir.resolve()):
                raise ValueError(f"Generated trajectory path escapes output directory: {traj_path}")

            if skip_existing and _has_matching_ok_trajectory(
                traj_path,
                task_fingerprint,
                model_name=model_name,
                task_id=task.id,
                lang=lang,
                run_index=run_index,
            ):
                emit(f"Skipping existing ok trajectory: {traj_path}")
                if progress_callback is not None:
                    progress_callback(
                        {**progress_event, "event": "run_skipped", "completed": completed_items}
                    )
                continue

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
                aborted_cost, cost_known = estimate_cost_usd(
                    model_name,
                    0,
                    0,
                    pricing_overrides=cfg.model_pricing_usd_per_1m,
                )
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
                        *[_serialize_message(HumanMessage(content=text)) for text in utterances],
                    ],
                    cost_usd=aborted_cost,
                    cost_known=cost_known,
                    cost_note=cost_note,
                    model_params=model_params,
                    run_config=run_config,
                    temperature_applied=initial_temp_applied,
                    terminated_reason="circuit_breaker",
                )
                state_record = StateDumpRecord(
                    model_id=model_name,
                    task_id=task.id,
                    lang=lang,
                    run_index=run_index,
                    run_fingerprint=task_fingerprint,
                    seed_state=seed_state,
                    final_state=seed_state,
                )
                write_trajectory(record, traj_path, overwrite=True)
                write_state_dump(state_record, state_path)
                written_paths.append(traj_path)
                if progress_callback is not None:
                    progress_callback(
                        {
                            **progress_event,
                            "event": "run_completed",
                            "completed": completed_items,
                            "status": "aborted",
                            "output_path": str(traj_path),
                            "known_cost_usd": cumulative_cost,
                        }
                    )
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
                    progress_turn = {"turn_index": 1, "turn_count": len(utterances)}
                    graph_callback: ProgressCallback | None = None
                    if progress_callback is not None:
                        base_event = dict(progress_event)
                        turn_state = progress_turn
                        cb = progress_callback

                        def graph_callback(
                            event: dict[str, Any],
                            *,
                            _base: dict[str, Any] = base_event,
                            _turn: dict[str, int] = turn_state,
                            _cb: ProgressCallback = cb,
                        ) -> None:
                            _cb({**_base, **_turn, **event})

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
                        control=control,
                        progress_callback=graph_callback,
                    )

                    start = time.perf_counter()
                    graph_state = AgentState(
                        messages=[
                            SystemMessage(content=system_prompt),
                            HumanMessage(content=utterances[0]),
                        ],
                        step_count=0,
                        max_steps=cfg.max_steps,
                        temperature_applied=initial_temp_applied,
                        terminated_reason=None,
                    )
                    final_graph_state: dict[str, Any] = graph.invoke(graph_state)
                    truncated_before_follow_up = False
                    for turn_index, follow_up in enumerate(utterances[1:], start=2):
                        if (
                            final_graph_state.get("status", "ok") != "ok"
                            or final_graph_state.get("terminated_reason") == "max_steps_reached"
                        ):
                            truncated_before_follow_up = (
                                final_graph_state.get("terminated_reason") == "max_steps_reached"
                            )
                            break
                        progress_turn["turn_index"] = turn_index
                        graph_state = AgentState(
                            messages=[
                                *final_graph_state["messages"],
                                HumanMessage(content=follow_up),
                            ],
                            step_count=int(final_graph_state.get("step_count", 0)),
                            max_steps=cfg.max_steps,
                            temperature_applied=bool(
                                final_graph_state.get("temperature_applied", True)
                            ),
                            status="ok",
                            model_calls=list(final_graph_state.get("model_calls", [])),
                            model_seconds=float(final_graph_state.get("model_seconds", 0.0)),
                            retry_count=int(final_graph_state.get("retry_count", 0)),
                            wait_seconds=float(final_graph_state.get("wait_seconds", 0.0)),
                            retry_wait_seconds=float(
                                final_graph_state.get("retry_wait_seconds", 0.0)
                            ),
                            pacing_wait_seconds=float(
                                final_graph_state.get("pacing_wait_seconds", 0.0)
                            ),
                            paused_seconds=float(final_graph_state.get("paused_seconds", 0.0)),
                            terminated_reason=None,
                        )
                        final_graph_state = graph.invoke(graph_state)
                    paused_seconds = float(final_graph_state.get("paused_seconds", 0.0))
                    latency = max(0.0, (time.perf_counter() - start) - paused_seconds)
                    terminated_reason = final_graph_state.get("terminated_reason")
                    if truncated_before_follow_up:
                        terminated_reason = "max_steps_reached_follow_up_skipped"

                    messages: list[BaseMessage] = list(final_graph_state["messages"])
                    tool_calls, tool_results, in_tok, out_tok, tot_tok = (
                        _extract_trajectory_details(messages)
                    )
                    cost_usd, cost_known = estimate_cost_usd(
                        model_name,
                        in_tok,
                        out_tok,
                        pricing_overrides=cfg.model_pricing_usd_per_1m,
                    )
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
                    retry_wait_seconds = float(
                        final_graph_state.get("retry_wait_seconds", wait_seconds)
                    )
                    pacing_wait_seconds = float(final_graph_state.get("pacing_wait_seconds", 0.0))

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
                retry_wait_seconds=round(retry_wait_seconds, 4),
                pacing_wait_seconds=round(pacing_wait_seconds, 4),
                paused_seconds=round(paused_seconds, 4),
                cost_usd=cost_usd,
                cost_known=cost_known,
                cost_note=cost_note,
                model_params=model_params,
                run_config=run_config,
                temperature_applied=temp_applied,
                terminated_reason=terminated_reason,
            )
            state_record = StateDumpRecord(
                model_id=model_name,
                task_id=task.id,
                lang=lang,
                run_index=run_index,
                run_fingerprint=task_fingerprint,
                seed_state=seed_state,
                final_state=final_state,
            )

            write_trajectory(record, traj_path, overwrite=True)
            write_state_dump(state_record, state_path)
            written_paths.append(traj_path)

            if progress_callback is not None:
                progress_callback(
                    {
                        **progress_event,
                        "event": "run_completed",
                        "completed": completed_items,
                        "status": run_status,
                        "output_path": str(traj_path),
                        "latency_seconds": round(latency, 4),
                        "retry_count": retry_count,
                        "wait_seconds": round(wait_seconds, 4),
                        "paused_seconds": round(paused_seconds, 4),
                        "known_cost_usd": cumulative_cost,
                    }
                )

            if cumulative_cost > cfg.budget_cap_usd:
                budget_exceeded = True
                budget_event = {
                    "event": "budget_exceeded",
                    "known_cost_usd": cumulative_cost,
                    "budget_cap_usd": cfg.budget_cap_usd,
                    "soft_cap": True,
                    "task_id": task.id,
                    "run_index": run_index,
                }
                if progress_callback is not None:
                    progress_callback(budget_event)
                emit(
                    f"Budget cap exceeded after completed run: known cost "
                    f"${cumulative_cost:.4f} > ${cfg.budget_cap_usd:.4f}; "
                    "remaining runs were not started."
                )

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


def _public_run_config(model_name: str, config: BenchmarkConfig) -> dict[str, Any]:
    """Return reproducibility settings without provider credentials."""
    values = _redact_public_value(config.model_dump(mode="json"))
    for secret_field in (
        "anthropic_api_key",
        "openai_api_key",
        "google_api_key",
        "openrouter_api_key",
        "nvidia_api_key",
    ):
        values.pop(secret_field, None)
    values["package_version"] = __version__
    values["harness_source_sha256"] = compute_source_hash()
    values["model_id"] = model_name
    return values


def _redact_public_value(value: Any, *, key: str = "") -> Any:
    """Remove credential-like values before settings enter run artifacts or browser APIs."""
    normalized_key = "".join(character for character in key.casefold() if character.isalnum())
    allowed_token_keys = frozenset(
        {
            "maxtokens",
            "maxcompletiontokens",
            "maxoutputtokens",
            "mintokens",
            "stoptoken",
            "stoptokens",
            "stoptokenids",
            "tokenbudget",
            "tokenizer",
        }
    )
    secret_exact_keys = frozenset(
        {
            "key",
            "token",
            "auth",
            "authentication",
            "authorization",
            "bearer",
            "cookie",
            "cookies",
            "sessionid",
        }
    )
    secret_markers = (
        "apikey",
        "privatekey",
        "accesskey",
        "clientkey",
        "signingkey",
        "secret",
        "password",
        "credential",
        "authorization",
        "authheader",
        "authkey",
        "authsecret",
        "authtoken",
        "authvalue",
        "accesstoken",
        "refreshtoken",
        "bearertoken",
        "idtoken",
        "sessionid",
    )
    is_secret_key = normalized_key not in allowed_token_keys and (
        normalized_key in secret_exact_keys
        or any(marker in normalized_key for marker in secret_markers)
    )
    if is_secret_key:
        return "<redacted>" if value is not None else None
    if isinstance(value, dict):
        return {
            str(name): _redact_public_value(item, key=str(name)) for name, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_public_value(item, key=key) for item in value]
    is_url_value = isinstance(value, str) and (
        normalized_key.endswith("baseurl")
        or value.lstrip().casefold().startswith(("http://", "https://"))
    )
    if is_url_value:
        try:
            parsed = urlsplit(value)
        except ValueError:
            return "<redacted-invalid-url>"
        host = parsed.hostname or ""
        try:
            if parsed.port is not None:
                host = f"{host}:{parsed.port}"
        except ValueError:
            return "<redacted-invalid-url>"

        def redact_url_fields(encoded: str) -> str:
            values = []
            for name, item in parse_qsl(encoded, keep_blank_values=True):
                normalized_name = "".join(
                    character for character in name.casefold() if character.isalnum()
                )
                is_secret = normalized_name in secret_exact_keys or any(
                    marker in normalized_name for marker in secret_markers
                )
                values.append((name, "<redacted>" if is_secret else item))
            return urlencode(values)

        query = redact_url_fields(parsed.query)
        fragment_key = "".join(
            character for character in parsed.fragment.casefold() if character.isalnum()
        )
        fragment = (
            ""
            if fragment_key.startswith("auth")
            or any(
                marker in fragment_key
                for marker in (
                    "key",
                    "token",
                    "password",
                    "secret",
                    "authorization",
                    "bearer",
                    "cookie",
                    "sessionid",
                )
            )
            else parsed.fragment
        )
        if (
            parsed.username is not None
            or parsed.password is not None
            or query != parsed.query
            or fragment != parsed.fragment
        ):
            return urlunsplit((parsed.scheme, host, parsed.path, query, fragment))
    return value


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

                total_turns = 1 + len(task.follow_up_turns)
                turn_utterances = [
                    task.utterance_hinglish_roman,
                    *(turn.utterance_hinglish_roman for turn in task.follow_up_turns),
                ]
                messages: list[BaseMessage] = []
                recorded_tool_calls: list[dict[str, Any]] = []
                exec_errors: list[str] = []
                global_call_idx = 0

                invalid_turns = [
                    gc.turn
                    for gc in task.gold_tool_calls
                    if gc.turn is not None and gc.turn > total_turns
                ]
                if invalid_turns:
                    exec_errors.append(
                        f"Gold tool call references turn {max(invalid_turns)} "
                        f"exceeding task turn count ({total_turns})"
                    )

                for turn_idx in range(1, total_turns + 1):
                    messages.append(HumanMessage(content=turn_utterances[turn_idx - 1]))
                    turn_calls = [
                        gc
                        for gc in task.gold_tool_calls
                        if (gc.turn if gc.turn is not None else 1) == turn_idx
                    ]
                    for gold_call in turn_calls:
                        global_call_idx += 1
                        call_id = f"gold-{global_call_idx}"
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
                                tool_calls=[
                                    {"name": gold_call.tool, "args": args_copy, "id": call_id}
                                ],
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
                    if exec_errors:
                        break
                    if turn_idx < total_turns:
                        messages.append(AIMessage(content="(follow-up turn checkpoint)"))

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
