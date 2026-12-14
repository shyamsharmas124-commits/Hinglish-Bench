"""Local-first web dashboard for experiment runs, reports, and task review."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import tempfile
import threading
import uuid
import zipfile
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel

from hinglish_bench import __version__
from hinglish_bench.config import BenchmarkConfig
from hinglish_bench.harness.control import RunControl
from hinglish_bench.harness.fingerprint import compute_source_hash, resolve_seed_path
from hinglish_bench.harness.runner import (
    _create_services,
    _public_run_config,
    replay_gold_tasks,
    run_benchmark,
)
from hinglish_bench.harness.trajectory import Language, load_trajectory
from hinglish_bench.scoring.report import (
    format_report_markdown,
    generate_report,
)
from hinglish_bench.scoring.state_diff import (
    compare_state,
    derive_failure_cause,
    score_trajectory_dir,
    summarize_state_diff,
)
from hinglish_bench.tasks.loader import (
    _validate_gold_tool_args,
    _validate_task_references,
    load_tasks,
    validate_tasks_file,
)
from hinglish_bench.tasks.schema import MUTATING_TABLE_NAMES, MUTATING_TOOL_NAMES, Task
from hinglish_bench.web_assets import get_app_html, load_dashboard_asset

MAX_REQUEST_BYTES = 8 * 1024 * 1024
CLI_ROOT_RUN_ID = "cli-root"
CLI_MODEL_PREFIX = "cli-model::"
DEFAULT_PILOT_DATASET = "data/pilot/tasks.jsonl"


def _compute_expected_state_delta(
    seed_state: dict[str, Any],
    final_state: dict[str, Any],
) -> dict[str, Any]:
    """Compute a minimal delta `expected_final_state` comparing `final_state` vs `seed_state`."""
    expected: dict[str, Any] = {}
    for service_name, final_svc in final_state.items():
        if not isinstance(final_svc, dict):
            continue
        seed_tables = (seed_state.get(service_name) or {}).get("tables", {})
        final_tables = final_svc.get("tables", {})
        if not isinstance(final_tables, dict):
            continue
        service_delta: dict[str, Any] = {}
        for table_name, final_rows in final_tables.items():
            if not isinstance(final_rows, list):
                continue
            seed_rows = seed_tables.get(table_name, [])
            if not isinstance(seed_rows, list):
                seed_rows = []
            if table_name in MUTATING_TABLE_NAMES:
                new_rows = final_rows[len(seed_rows) :]
                if new_rows:
                    service_delta[table_name] = new_rows
            else:
                changed = [
                    row
                    for idx, row in enumerate(final_rows)
                    if idx >= len(seed_rows) or row != seed_rows[idx]
                ]
                if changed:
                    service_delta[table_name] = changed
        if service_delta:
            expected[service_name] = {"tables": service_delta}
    return expected


class DashboardManager:
    """Owns the active run and the filesystem roots exposed by the local dashboard."""

    def __init__(self, workspace: Path | None = None) -> None:
        self.workspace = (workspace or Path.cwd()).resolve()
        self.data_root = (self.workspace / "data").resolve()
        self.seeds_dir = (self.data_root / "seeds").resolve()
        self.runs_root = (self.workspace / "runs").resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._stream_cond = threading.Condition(self._lock)
        self._stream_seq = 0
        self._shutting_down = False
        self._thread: threading.Thread | None = None
        self._control: RunControl | None = None
        self._snapshot: dict[str, Any] = {"status": "idle", "events": []}
        self._events: list[dict[str, Any]] = []
        self._report_cache: dict[tuple[str, str, float], Any] = {}

    def _data_path(self, relative: str) -> Path:
        candidate = (self.workspace / relative).resolve()
        if not candidate.is_relative_to(self.data_root) or candidate.suffix.casefold() != ".jsonl":
            raise ValueError("Dataset must be a JSONL file inside the workspace data directory")
        if not candidate.is_file():
            raise FileNotFoundError(f"Dataset not found: {relative}")
        return candidate

    def _split_run_id(self, run_id: str) -> tuple[Path, str | None]:
        if run_id == CLI_ROOT_RUN_ID:
            return self.runs_root, None
        if run_id.startswith(CLI_MODEL_PREFIX):
            model_filter = run_id.removeprefix(CLI_MODEL_PREFIX).strip()
            if not model_filter:
                raise ValueError("Invalid CLI model run ID")
            return self.runs_root, model_filter
        if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError("Invalid run ID")
        candidate = (self.runs_root / run_id).resolve()
        if not candidate.is_relative_to(self.runs_root) or not candidate.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_id}")
        return candidate, None

    def _run_path(self, run_id: str) -> Path:
        run_dir, _ = self._split_run_id(run_id)
        return run_dir

    def _default_dataset_for_run(self, run_dir: Path, dataset: str | None = None) -> Path:
        if dataset:
            return self._data_path(dataset)
        manifest_path = run_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                task_file = manifest.get("task_file")
                if isinstance(task_file, str) and task_file:
                    return self._data_path(task_file)
            except OSError, json.JSONDecodeError, FileNotFoundError, ValueError:
                pass
        return self._data_path(DEFAULT_PILOT_DATASET)

    def _bump_stream(self) -> None:
        self._stream_seq += 1
        self._stream_cond.notify_all()

    def _push(self, event: dict[str, Any]) -> None:
        entry = {"time": datetime.now().astimezone().isoformat(), **event}
        with self._stream_cond:
            self._events.append(entry)
            self._events = self._events[-500:]
            self._snapshot["events"] = list(self._events)
            event_name = event.get("event")
            if event_name in {
                "run_started",
                "run_completed",
                "run_skipped",
                "model_attempt",
                "model_response",
                "tool_started",
                "tool_completed",
                "model_retry",
                "pacing_wait",
            }:
                self._snapshot["current"] = {k: v for k, v in entry.items() if k != "time"}
            if event_name in {"run_completed", "run_skipped"}:
                offset = int(event.get("_batch_offset", 0))
                self._snapshot["completed"] = offset + int(event.get("completed", 0))
            if event.get("known_cost_usd") is not None:
                base_cost = float(self._snapshot.get("_prior_langs_cost", 0.0))
                self._snapshot["known_cost_usd"] = round(
                    base_cost + float(event["known_cost_usd"]), 6
                )
            if event_name == "budget_exceeded":
                self._snapshot["budget_exceeded"] = event
            self._bump_stream()

    def _log(self, message: str) -> None:
        self._push({"event": "log", "message": message})

    def start_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        dataset = self._data_path(str(payload.get("dataset", DEFAULT_PILOT_DATASET)))
        if dataset.name.casefold() == "templates.jsonl":
            raise ValueError("Template collections are authoring examples, not runnable datasets")
        task_count, task_errors = validate_tasks_file(dataset, seeds_dir=self.seeds_dir)
        if task_errors:
            raise ValueError("Dataset preflight failed:\n" + "\n".join(task_errors))
        tasks = load_tasks(dataset, skip_templates_in_pilot=True)
        if any(task.id.startswith("tmpl-") for task in tasks):
            raise ValueError("Datasets containing template examples are not runnable")
        raw_task_ids = payload.get("task_ids")
        selected_task_ids: list[str] | None = None
        if isinstance(raw_task_ids, str) and raw_task_ids.strip():
            selected_task_ids = [item.strip() for item in raw_task_ids.split(",") if item.strip()]
        elif isinstance(raw_task_ids, list) and raw_task_ids:
            selected_task_ids = [str(item).strip() for item in raw_task_ids if str(item).strip()]
        if selected_task_ids is not None:
            wanted = set(selected_task_ids)
            tasks = [task for task in tasks if task.id in wanted]
            if not tasks:
                raise ValueError("No matching tasks found for selected task_ids")
            task_count = len(tasks)

        model_id = str(payload.get("model_id", "")).strip()
        if not model_id or len(model_id) > 200:
            raise ValueError("Enter a model ID (maximum 200 characters)")
        raw_lang = str(payload.get("lang", "hinglish"))
        if raw_lang == "hinglish":
            langs: list[Language] = ["hinglish"]
        elif raw_lang == "english":
            langs = ["english"]
        elif raw_lang == "both":
            langs = ["hinglish", "english"]
        else:
            raise ValueError("Language must be hinglish, english, or both")

        try:
            runs = int(payload.get("runs", 1))
            max_steps = int(payload.get("max_steps", 15))
            max_retries = int(payload.get("max_retries", 2))
            retry_base_wait = float(payload.get("retry_base_wait_seconds", 1.0))
            rate_limit_retries = int(payload.get("rate_limit_max_retries", 5))
            rate_limit_base_wait = float(payload.get("rate_limit_base_wait_seconds", 5.0))
            rate_limit_max_wait = float(payload.get("rate_limit_max_wait_seconds", 60.0))
            circuit_breaker_threshold = int(payload.get("circuit_breaker_threshold", 3))
            request_timeout = float(payload.get("request_timeout_seconds", 60.0))
            requests_per_minute = float(payload.get("max_requests_per_minute", 30.0))
            budget = float(payload.get("budget_cap_usd", 5.0))
        except (TypeError, ValueError) as exc:
            raise ValueError("Run settings must be valid numbers") from exc

        if not 1 <= runs <= 1000:
            raise ValueError("Runs per task must be between 1 and 1000")
        if not 1 <= max_steps <= 100 or not 0 <= max_retries <= 20:
            raise ValueError("Step count must be 1–100 and retries must be 0–20")
        if not 0 <= rate_limit_retries <= 50 or not 1 <= circuit_breaker_threshold <= 100:
            raise ValueError("Rate-limit retries must be 0–50 and circuit threshold 1–100")
        wait_values = (retry_base_wait, rate_limit_base_wait, rate_limit_max_wait)
        if any(value < 0 or not value < float("inf") for value in wait_values):
            raise ValueError("Retry wait settings must be finite non-negative numbers")
        if request_timeout <= 0 or not request_timeout < float("inf"):
            raise ValueError("Request timeout must be a finite positive number")
        if requests_per_minute < 0 or not requests_per_minute < float("inf"):
            raise ValueError("Request rate must be a finite non-negative number")
        if budget < 0 or budget != budget or budget == float("inf"):
            raise ValueError("Budget cap must be a finite non-negative number")

        extra_params_raw = str(payload.get("model_extra_params_json", "")).strip()
        override_extra = bool(payload.get("override_model_extra_params", False))
        parsed_extra: dict[str, Any] | None = None
        if extra_params_raw:
            try:
                loaded_extra = json.loads(extra_params_raw)
            except json.JSONDecodeError as exc:
                raise ValueError("Model-specific request parameters must be valid JSON") from exc
            if not isinstance(loaded_extra, dict):
                raise ValueError("Model-specific request parameters must be a JSON object")
            parsed_extra = loaded_extra

        with self._stream_cond:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("A dashboard run is already active")
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            run_id = f"dashboard-{stamp}-{uuid.uuid4().hex[:8]}"
            run_dir = self.runs_root / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            base_config = BenchmarkConfig.from_env()
            default_for_model = base_config.extra_params_for_model(model_id)
            merged_extra_params = dict(base_config.model_extra_params)
            if override_extra:
                merged_extra_params[model_id] = parsed_extra or {}
            elif parsed_extra:
                # Preserve existing defaults if user kept empty `{}` or supplied partial overrides.
                merged_extra_params[model_id] = {**default_for_model, **parsed_extra}

            config = base_config.model_copy(
                update={
                    "budget_cap_usd": budget,
                    "max_steps": max_steps,
                    "max_retries": max_retries,
                    "retry_base_wait_seconds": retry_base_wait,
                    "rate_limit_max_retries": rate_limit_retries,
                    "rate_limit_base_wait_seconds": rate_limit_base_wait,
                    "rate_limit_max_wait_seconds": rate_limit_max_wait,
                    "circuit_breaker_threshold": circuit_breaker_threshold,
                    "request_timeout_seconds": request_timeout,
                    "max_requests_per_minute": requests_per_minute,
                    "model_timeouts": {
                        **base_config.model_timeouts,
                        model_id: request_timeout,
                    },
                    "model_extra_params": merged_extra_params,
                }
            )
            manifest = {
                "manifest_version": 1,
                "run_id": run_id,
                "status": "running",
                "started_at": datetime.now().astimezone().isoformat(),
                "task_file": str(dataset.relative_to(self.workspace)).replace("\\", "/"),
                "task_file_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "seed_file_sha256": {
                    resolve_seed_path(service, task.seed_id_for_service(service), self.seeds_dir)
                    .relative_to(self.seeds_dir)
                    .as_posix(): hashlib.sha256(
                        resolve_seed_path(
                            service, task.seed_id_for_service(service), self.seeds_dir
                        ).read_bytes()
                    ).hexdigest()
                    for task in tasks
                    for service in task.services
                },
                "package_version": __version__,
                "harness_source_sha256": compute_source_hash(),
                "model_id": model_id,
                "lang": raw_lang,
                "langs": list(langs),
                "runs_per_task": runs,
                "max_steps": max_steps,
                "request_timeout_seconds": request_timeout,
                "max_retries": max_retries,
                "retry_base_wait_seconds": retry_base_wait,
                "rate_limit_max_retries": rate_limit_retries,
                "rate_limit_base_wait_seconds": rate_limit_base_wait,
                "rate_limit_max_wait_seconds": rate_limit_max_wait,
                "circuit_breaker_threshold": circuit_breaker_threshold,
                "max_requests_per_minute": requests_per_minute,
                "run_config": _public_run_config(model_id, config),
            }
            self._write_json(run_dir / "manifest.json", manifest)
            self._control = RunControl()
            self._events = []
            self._snapshot = {
                "status": "running",
                "run_id": run_id,
                "model_id": model_id,
                "dataset": manifest["task_file"],
                "lang": raw_lang,
                "langs": list(langs),
                "started_at": manifest["started_at"],
                "total": task_count * runs * len(langs),
                "completed": 0,
                "known_cost_usd": 0.0,
                "events": [],
                "manifest": manifest,
                "_prior_langs_cost": 0.0,
            }
            self._bump_stream()
            self._thread = threading.Thread(
                target=self._run_worker,
                args=(
                    dataset,
                    run_dir,
                    run_id,
                    model_id,
                    langs,
                    runs,
                    task_count,
                    selected_task_ids,
                    config,
                    self._control,
                ),
                name=f"hinglish-bench-{run_id}",
                daemon=True,
            )
            self._thread.start()
            return self.run_snapshot()

    def _run_worker(
        self,
        dataset: Path,
        run_dir: Path,
        run_id: str,
        model_id: str,
        langs: list[Language],
        runs: int,
        task_count: int,
        task_ids: list[str] | None,
        config: BenchmarkConfig,
        control: RunControl,
    ) -> None:
        all_paths: list[Path] = []
        expected_total = task_count * runs * len(langs)
        try:
            for idx, active_lang in enumerate(langs):
                if control.cancelled:
                    break
                with self._lock:
                    if self._snapshot.get("budget_exceeded"):
                        break
                    prior_cost = float(self._snapshot.get("known_cost_usd", 0.0))
                    self._snapshot["_prior_langs_cost"] = prior_cost
                batch_offset = idx * task_count * runs
                remaining_budget = max(0.0, config.budget_cap_usd - prior_cost)
                lang_config = config.model_copy(update={"budget_cap_usd": remaining_budget})

                def lang_progress(
                    event: dict[str, Any],
                    *,
                    _offset: int = batch_offset,
                ) -> None:
                    self._push({**event, "_batch_offset": _offset})

                paths = run_benchmark(
                    task_file=dataset,
                    model_name=model_id,
                    runs=runs,
                    lang=active_lang,
                    output_dir=run_dir,
                    seeds_dir=self.seeds_dir,
                    config=lang_config,
                    status_callback=self._log,
                    progress_callback=lang_progress,
                    control=control,
                    task_ids=task_ids,
                )
                all_paths.extend(paths)

            scored = (
                score_trajectory_dir(run_dir, dataset, seeds_dir=self.seeds_dir)
                if all_paths
                else None
            )
            all_results = (
                [
                    item.model_dump(mode="json")
                    for item in [
                        *(scored.runs if scored else []),
                        *(scored.error_runs if scored else []),
                        *(scored.aborted_runs if scored else []),
                    ]
                ]
                if scored
                else []
            )
            with self._stream_cond:
                budget_exceeded = self._snapshot.get("budget_exceeded")
                all_completed = len(all_paths) >= expected_total
                cancel_after_done = bool(control.cancelled and all_completed)
                final_status = (
                    "cancelled" if (control.cancelled and not all_completed) else "completed"
                )
                if budget_exceeded:
                    final_status = "partial_budget_cap"
                finished_at = datetime.now().astimezone().isoformat()
                self._snapshot.update(
                    {
                        "status": final_status,
                        "completed_paths": len(all_paths),
                        "results": all_results,
                        "pass_at_1": scored.pass_at_1_by_model_lang if scored else {},
                        "error_runs": len(scored.error_runs) if scored else 0,
                        "aborted_runs": len(scored.aborted_runs) if scored else 0,
                        "cancel_requested_after_completion": cancel_after_done,
                        "finished_at": finished_at,
                    }
                )
                manifest = dict(self._snapshot.get("manifest", {}))
                manifest.update(
                    {
                        "status": final_status,
                        "finished_at": finished_at,
                        "trajectory_count": len(all_paths),
                    }
                )
                if cancel_after_done:
                    manifest["cancel_requested_after_completion"] = True
                if budget_exceeded:
                    manifest["budget_exceeded"] = budget_exceeded
                self._snapshot["manifest"] = manifest
                self._bump_stream()
            self._write_json(run_dir / "manifest.json", manifest)
            self._push({"event": "run_finished", "status": final_status, "run_id": run_id})
        except Exception as exc:  # noqa: BLE001
            finished_at = datetime.now().astimezone().isoformat()
            err_text = f"{type(exc).__name__}: {exc}"
            with self._stream_cond:
                self._snapshot.update(
                    {
                        "status": "error",
                        "error": err_text,
                        "finished_at": finished_at,
                    }
                )
                manifest = dict(self._snapshot.get("manifest", {}))
                manifest.update(
                    {
                        "status": "error",
                        "error": err_text,
                        "finished_at": finished_at,
                    }
                )
                self._snapshot["manifest"] = manifest
                self._bump_stream()
            self._write_json(run_dir / "manifest.json", manifest)
            self._log(f"Run failed: {err_text}")

    def control_run(self, action: str) -> dict[str, Any]:
        with self._stream_cond:
            status = self._snapshot.get("status")
            if self._control is None or self._thread is None or not self._thread.is_alive():
                raise RuntimeError("There is no active run to control")
            if action == "pause":
                if status != "running":
                    raise RuntimeError("Only a running benchmark can be paused")
                self._control.pause()
                self._snapshot["status"] = "paused"
            elif action == "resume":
                if status != "paused":
                    raise RuntimeError("Only a paused benchmark can be resumed")
                self._control.resume()
                self._snapshot["status"] = "running"
            elif action == "cancel":
                if status not in {"running", "paused"}:
                    raise RuntimeError("There is no active run to cancel")
                self._control.cancel()
                self._snapshot["status"] = "cancelling"
            else:
                raise ValueError("Action must be pause, resume, or cancel")
            self._bump_stream()
            return self.run_snapshot()

    def run_snapshot(self) -> dict[str, Any]:
        with self._lock:
            snapshot = {k: v for k, v in self._snapshot.items() if not k.startswith("_")}
            snapshot["events"] = list(self._events)
            snapshot["seq"] = self._stream_seq
            if self._control is not None:
                snapshot["paused"] = self._control.paused
                snapshot["cancel_requested"] = self._control.cancelled
            return snapshot

    def close(self) -> None:
        with self._stream_cond:
            self._shutting_down = True
            self._stream_cond.notify_all()

    def wait_for_snapshot_after(
        self, last_seq: int, timeout: float = 15.0
    ) -> tuple[int, dict[str, Any]]:
        with self._stream_cond:
            if self._stream_seq == last_seq and not self._shutting_down:
                self._stream_cond.wait_for(
                    lambda: self._stream_seq != last_seq or self._shutting_down,
                    timeout=timeout,
                )
            return self._stream_seq, self.run_snapshot()

    def datasets(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for path in sorted(self.data_root.rglob("*.jsonl")):
            if not path.is_file():
                continue
            relative = path.relative_to(self.workspace).as_posix()
            count, errors = validate_tasks_file(path, seeds_dir=self.seeds_dir)
            is_template_collection = path.name.casefold() == "templates.jsonl"
            if not errors and count:
                with contextlib.suppress(ValueError, OSError):
                    is_template_collection = is_template_collection or any(
                        task.id.startswith("tmpl-")
                        for task in load_tasks(path, skip_templates_in_pilot=True)
                    )
            result.append(
                {
                    "path": relative,
                    "name": path.stem,
                    "is_template_collection": is_template_collection,
                    "runnable": not errors and not is_template_collection,
                    "task_count": count,
                    "valid": not errors,
                    "errors": errors[:5],
                }
            )
        return result

    def coverage(self, relative: str) -> dict[str, Any]:
        dataset = self._data_path(relative)
        tasks = load_tasks(dataset, skip_templates_in_pilot=True)
        stored_reviews = self._reviews()
        categories: dict[str, int] = {}
        services: dict[str, int] = {}
        difficulties: dict[str, int] = {}
        tags: dict[str, int] = {}
        operations: dict[str, int] = {}
        action_modes = {"state-changing": 0, "read-only": 0}
        for task in tasks:
            categories[task.category] = categories.get(task.category, 0) + 1
            difficulties[task.difficulty] = difficulties.get(task.difficulty, 0) + 1
            for service in task.services:
                services[service] = services.get(service, 0) + 1
            for tag in task.tags:
                tags[tag] = tags.get(tag, 0) + 1
            for call in task.gold_tool_calls:
                operations[call.tool] = operations.get(call.tool, 0) + 1
            mode = (
                "state-changing"
                if any(call.tool in MUTATING_TOOL_NAMES for call in task.gold_tool_calls)
                else "read-only"
            )
            action_modes[mode] += 1

        dataset_key = Path(relative).as_posix()
        reviews: dict[str, dict[str, Any]] = {}
        for task in tasks:
            raw_review = stored_reviews.get(
                self._review_key(dataset_key, task.id)
            ) or stored_reviews.get(task.id, {})
            review = raw_review if isinstance(raw_review, dict) else {}
            current_hash = hashlib.sha256(task.model_dump_json().encode("utf-8")).hexdigest()
            approved_hash = review.get("approved_task_sha256")
            if approved_hash is None and review.get("status") == "approved":
                approved_hash = review.get("reviewed_task_sha256")
            reviews[task.id] = {
                **review,
                "stale": bool(approved_hash and approved_hash != current_hash),
                "current_task_sha256": current_hash,
            }
        reviewed = sum(
            1
            for task in tasks
            if reviews[task.id].get("status") == "approved"
            and not reviews[task.id].get("stale")
            and isinstance(reviews[task.id].get("reviewer_id"), str)
            and reviews[task.id]["reviewer_id"].casefold() != task.annotator_id.casefold()
        )
        return {
            "dataset": relative,
            "task_count": len(tasks),
            "categories": dict(sorted(categories.items())),
            "services": dict(sorted(services.items())),
            "difficulties": dict(sorted(difficulties.items())),
            "tags": dict(sorted(tags.items())),
            "operations": dict(sorted(operations.items())),
            "action_modes": action_modes,
            "ambiguity": {
                "clarification_required": sum(task.expect_clarification for task in tasks),
                "ambiguity_tagged": sum(
                    any(tag == "ambiguous" or tag.startswith("ambiguity") for tag in task.tags)
                    for task in tasks
                ),
            },
            "language_pairs": {"paired": len(tasks), "missing_twin": 0},
            "independently_reviewed": reviewed,
            "pending_review": len(tasks) - reviewed,
            "tasks": [task.model_dump(mode="json") for task in tasks],
            "reviews": reviews,
        }

    def _resolve_authoring_target(
        self,
        *,
        target_dataset: str | None,
        source_dataset: str | None,
    ) -> Path:
        authoring_dir = (self.data_root / "authoring").resolve()
        authoring_dir.mkdir(parents=True, exist_ok=True)
        if target_dataset:
            candidate = (self.workspace / target_dataset).resolve()
            if candidate.is_relative_to(authoring_dir) and candidate.suffix.casefold() == ".jsonl":
                return candidate
        if source_dataset:
            src_name = Path(source_dataset).name
            if src_name.casefold().endswith(".jsonl"):
                derived = (authoring_dir / src_name).resolve()
                if derived.is_relative_to(authoring_dir):
                    if not derived.exists():
                        src_path = (self.workspace / source_dataset).resolve()
                        if src_path.is_relative_to(self.data_root) and src_path.is_file():
                            sibling_tasks = load_tasks(src_path, skip_templates_in_pilot=True)
                            if sibling_tasks:
                                rows = [item.model_dump_json() for item in sibling_tasks]
                                self._atomic_write(derived, "\n".join(rows) + "\n")
                    return derived
        return authoring_dir / "tasks.jsonl"

    def save_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        task = Task.model_validate(payload.get("task", payload))
        errors = _validate_task_references(task, seeds_dir=self.seeds_dir)
        if errors:
            raise ValueError("; ".join(errors))
        target_dataset = payload.get("target_dataset")
        source_dataset = payload.get("source_dataset")
        task_file = self._resolve_authoring_target(
            target_dataset=str(target_dataset) if target_dataset else None,
            source_dataset=str(source_dataset) if source_dataset else None,
        )
        existing = load_tasks(task_file) if task_file.exists() else []
        replacement = {item.id: item for item in existing}
        replacement[task.id] = task
        rows = [
            item.model_dump_json()
            for item in sorted(replacement.values(), key=lambda item: item.id)
        ]
        self._atomic_write(task_file, "\n".join(rows) + "\n")
        rel_dataset = task_file.relative_to(self.workspace).as_posix()
        self.review_task(
            {
                "task_id": task.id,
                "dataset": rel_dataset,
                "status": "needs-review",
                "reviewer_id": task.reviewer_id,
                "notes": "Saved from task editor; awaiting independent review.",
                "sync_to_dataset": False,
            }
        )
        return {"task_id": task.id, "dataset": rel_dataset, "saved": True}

    def review_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        task_id = str(payload.get("task_id", ""))
        status = str(payload.get("status", "needs-review"))
        reviewer_id = str(payload.get("reviewer_id", "")).strip()
        notes = str(payload.get("notes", ""))[:4000]
        sync_to_dataset = bool(payload.get("sync_to_dataset", status == "approved"))
        if status not in {"draft", "needs-review", "approved", "rejected"}:
            raise ValueError("Review status must be draft, needs-review, approved, or rejected")
        dataset = payload.get("dataset")
        task = self.find_task(task_id, dataset=str(dataset) if dataset else None)
        if status == "approved" and (
            not reviewer_id
            or reviewer_id.casefold() in {"tbd", "unknown"}
            or reviewer_id.casefold() == task.annotator_id.casefold()
        ):
            raise ValueError(
                "Approval requires an identified reviewer different from the annotator"
            )
        if status == "approved":
            if not dataset:
                raise ValueError("Approval must name the dataset containing this task")
            dataset_path = self._data_path(str(dataset))
            _, dataset_errors = validate_tasks_file(dataset_path, seeds_dir=self.seeds_dir)
            if dataset_errors:
                raise ValueError("Dataset preflight failed: " + "; ".join(dataset_errors))
            errors = _validate_task_references(task, seeds_dir=self.seeds_dir)
            errors.extend(_validate_gold_tool_args(task, seeds_dir=self.seeds_dir))
            if errors:
                raise ValueError("Task preflight failed: " + "; ".join(errors))
            with tempfile.TemporaryDirectory() as temp_dir:
                tmp_task_file = Path(temp_dir) / "task.jsonl"
                tmp_task_file.write_text(task.model_dump_json() + "\n", encoding="utf-8")
                replay = replay_gold_tasks(tmp_task_file, seeds_dir=self.seeds_dir)
            failed = [result for result in replay if not result.passed]
            if failed:
                reasons = [reason for result in failed for reason in result.reasons]
                raise ValueError("Gold replay failed: " + "; ".join(reasons))
            if sync_to_dataset and reviewer_id and task.reviewer_id != reviewer_id:
                task = task.model_copy(update={"reviewer_id": reviewer_id})
                existing_tasks = load_tasks(dataset_path, skip_templates_in_pilot=False)
                updated_rows = [
                    (task if item.id == task.id else item).model_dump_json()
                    for item in existing_tasks
                ]
                self._atomic_write(dataset_path, "\n".join(updated_rows) + "\n")

        task_hash = hashlib.sha256(task.model_dump_json().encode("utf-8")).hexdigest()
        reviews = self._reviews()
        review_key = (
            self._review_key(Path(str(dataset)).as_posix(), task_id) if dataset else task_id
        )
        previous_review = reviews.get(review_key)
        review_record: dict[str, Any] = {
            "status": status,
            "reviewer_id": reviewer_id,
            "notes": notes,
            "reviewed_task_sha256": task_hash,
            "updated_at": datetime.now().astimezone().isoformat(),
            "synced_to_dataset": bool(status == "approved" and sync_to_dataset),
        }
        if status == "approved":
            review_record["approved_task_snapshot"] = task.model_dump(mode="json")
            review_record["approved_task_sha256"] = task_hash
        elif isinstance(previous_review, dict):
            for key in ("approved_task_sha256", "approved_task_snapshot"):
                if key in previous_review:
                    review_record[key] = previous_review[key]
        reviews[review_key] = review_record
        self._write_json(self.data_root / "authoring" / "reviews.json", reviews)
        return {"task_id": task_id, **reviews[review_key]}

    def replay_task_preview(self, task_obj: dict[str, Any]) -> dict[str, Any]:
        """Execute `gold_tool_calls` in a sandbox and return state + suggested delta."""
        task = Task.model_validate(task_obj)
        errors = _validate_task_references(task, seeds_dir=self.seeds_dir)
        if errors:
            raise ValueError("; ".join(errors))
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            services = _create_services(task, temp_path, self.seeds_dir)
            try:
                seed_state = {name: svc.dump_state() for name, svc in services.items()}
                tools_map = {
                    tool.name: tool for svc in services.values() for tool in svc.get_tools()
                }
                exec_errors: list[str] = []
                total_turns = 1 + len(task.follow_up_turns)
                turn_utterances = [
                    task.utterance_hinglish_roman,
                    *(turn.utterance_hinglish_roman for turn in task.follow_up_turns),
                ]
                messages: list[Any] = []
                recorded_tool_calls: list[dict[str, Any]] = []
                call_num = 0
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
                    if exec_errors:
                        break
                    messages.append(HumanMessage(content=turn_utterances[turn_idx - 1]))
                    turn_calls = [
                        gc
                        for gc in task.gold_tool_calls
                        if (gc.turn if gc.turn is not None else 1) == turn_idx
                    ]
                    for gc in turn_calls:
                        call_num += 1
                        call_id = f"gold-{call_num}"
                        tool = tools_map.get(gc.tool)
                        if tool is None:
                            exec_errors.append(
                                f"Gold tool '{gc.tool}' unavailable in {task.services}"
                            )
                            break
                        args_copy = dict(gc.args)
                        messages.append(
                            AIMessage(
                                content="",
                                tool_calls=[{"name": gc.tool, "args": args_copy, "id": call_id}],
                            )
                        )
                        recorded_tool_calls.append(
                            {"name": gc.tool, "args": args_copy, "id": call_id}
                        )
                        try:
                            out = tool.invoke(args_copy)
                        except Exception as exc:  # noqa: BLE001
                            exec_errors.append(
                                f"Gold tool '{gc.tool}' raised {type(exc).__name__}: {exc}"
                            )
                            break
                        content = out.model_dump_json() if isinstance(out, BaseModel) else str(out)
                        messages.append(
                            ToolMessage(content=content, name=gc.tool, tool_call_id=call_id)
                        )
                    if exec_errors:
                        break
                    if turn_idx < total_turns:
                        messages.append(AIMessage(content="(follow-up turn checkpoint)"))
                final_state = {name: svc.dump_state() for name, svc in services.items()}
            finally:
                for svc in services.values():
                    svc.dispose()

        suggested_expected = _compute_expected_state_delta(seed_state, final_state)
        temp_file_results: list[dict[str, Any]]
        if exec_errors:
            temp_file_results = [{"task_id": task.id, "passed": False, "reasons": exec_errors}]
        else:
            diff = compare_state(
                actual_state=final_state,
                expected_final_state=task.expected_final_state,
                must_not_do=task.must_not_do,
                seed_state=seed_state,
                expect_no_state_change=task.expect_no_state_change,
                expect_clarification=task.expect_clarification,
                allow_extra_rows=task.allow_extra_rows,
                messages=messages,
                tool_calls=recorded_tool_calls,
            )
            temp_file_results = [
                {
                    "task_id": task.id,
                    "passed": diff.passed,
                    "reasons": [*diff.mismatches, *diff.forbidden_actions_triggered]
                    or (["flag-only task consistent"] if task.expect_no_state_change else []),
                }
            ]
        return {
            "results": temp_file_results,
            "seed_state": seed_state,
            "final_state": final_state,
            "suggested_expected_state": suggested_expected,
            "state_summary": summarize_state_diff(seed_state, final_state),
        }

    @staticmethod
    def _review_key(dataset: str, task_id: str) -> str:
        return f"{dataset}::{task_id}"

    def find_task(self, task_id: str, *, dataset: str | None = None) -> Task:
        paths = [self._data_path(dataset)] if dataset else self.data_root.rglob("*.jsonl")
        for path in paths:
            try:
                for task in load_tasks(path, skip_templates_in_pilot=True):
                    if task.id == task_id:
                        return task
            except ValueError, OSError:
                continue
        raise FileNotFoundError(f"Task not found: {task_id}")

    def _reviews(self) -> dict[str, dict[str, Any]]:
        path = self.data_root / "authoring" / "reviews.json"
        if not path.exists():
            return {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}

    def _triage_notes(self) -> dict[str, dict[str, Any]]:
        path = self.data_root / "authoring" / "triage.json"
        if not path.exists():
            return {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}

    def save_triage(self, payload: dict[str, Any]) -> dict[str, Any]:
        filename = str(payload.get("filename", "")).strip()
        run_id = str(payload.get("run_id", "")).strip()
        override_cause = str(payload.get("human_cause", "")).strip()
        note = str(payload.get("note", ""))[:4000]
        if not filename or Path(filename).name != filename or not filename.endswith(".jsonl"):
            raise ValueError("Valid trajectory filename is required")
        triage = self._triage_notes()
        key = f"{run_id or 'global'}::{filename}"
        triage[key] = {
            "run_id": run_id or None,
            "filename": filename,
            "human_cause": override_cause or None,
            "note": note,
            "updated_at": datetime.now().astimezone().isoformat(),
        }
        self._write_json(self.data_root / "authoring" / "triage.json", triage)
        return triage[key]

    def _resolve_trajectory_file(self, name: str, run_id: str | None = None) -> Path:
        if (
            not name
            or Path(name).name != name
            or not name.endswith(".jsonl")
            or any(ch in name for ch in "*?[]")
        ):
            raise ValueError("Trajectory must be an exact JSONL filename")
        if run_id:
            run_dir = self._run_path(run_id)
            path = (run_dir / name).resolve()
            allowed_root = run_dir
        else:
            matches = [
                candidate
                for candidate in self.runs_root.rglob("*.jsonl")
                if candidate.is_file() and candidate.name == name
            ]
            if len(matches) > 1:
                raise ValueError("Trajectory name is ambiguous; include its run ID")
            path = matches[0].resolve() if matches else self.runs_root / name
            allowed_root = self.runs_root
        if not path.is_relative_to(allowed_root) or not path.is_file():
            raise FileNotFoundError(f"Trajectory not found: {name}")
        return path

    def trajectory(
        self,
        name: str,
        run_id: str | None = None,
        dataset: str | None = None,
    ) -> dict[str, Any]:
        path = self._resolve_trajectory_file(name, run_id=run_id)
        records = load_trajectory(path)
        state_path = path.with_suffix(".state.json")
        state: dict[str, Any] | None = None
        state_warning: str | None = None
        if state_path.exists():
            raw_state = json.loads(state_path.read_text(encoding="utf-8"))
            state = raw_state
            if records:
                rec = records[-1]
                if (
                    raw_state.get("model_id") != rec.model_id
                    or raw_state.get("task_id") != rec.task_id
                    or raw_state.get("lang") != rec.lang
                    or raw_state.get("run_index") != rec.run_index
                ):
                    state_warning = "State dump metadata does not match trajectory header."

        task: Task | None = None
        if records:
            manifest_path = path.parent / "manifest.json"
            dataset_hint = dataset
            if not dataset_hint and manifest_path.is_file():
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    dataset_hint = manifest.get("task_file")
            with contextlib.suppress(FileNotFoundError):
                task = self.find_task(records[-1].task_id, dataset=dataset_hint)

        diff_info: dict[str, Any] | None = None
        twin_filename: str | None = None
        if records:
            rec = records[-1]
            opposite_lang = "english" if rec.lang == "hinglish" else "hinglish"
            expected_twin_name = path.name.replace(f"__{rec.lang}__", f"__{opposite_lang}__")
            if (path.parent / expected_twin_name).is_file():
                twin_filename = expected_twin_name
            if task is not None and state is not None:
                seed_state = state.get("seed_state", {})
                final_state = state.get("final_state", {})
                if rec.status == "ok":
                    diff = compare_state(
                        actual_state=final_state,
                        expected_final_state=task.expected_final_state,
                        must_not_do=task.must_not_do,
                        seed_state=seed_state,
                        expect_no_state_change=task.expect_no_state_change,
                        expect_clarification=task.expect_clarification,
                        expect_reply_mentions=task.expect_reply_mentions,
                        allow_extra_rows=task.allow_extra_rows,
                        messages=rec.messages,
                        tool_calls=rec.tool_calls,
                    )
                    cause, detail = derive_failure_cause(
                        status="ok",
                        error_type=rec.error_type,
                        task=task,
                        diff=diff,
                        messages=rec.messages,
                        tool_calls=rec.tool_calls,
                        tool_results=rec.tool_results,
                        seed_state=seed_state,
                        actual_state=final_state,
                        lang=rec.lang,
                        seeds_dir=self.seeds_dir,
                    )
                    diff_info = {
                        "passed": diff.passed,
                        "failure_cause": cause,
                        "failure_detail": detail,
                        "mismatches": diff.mismatches,
                        "forbidden_actions_triggered": diff.forbidden_actions_triggered,
                        "reply_mention_failures": diff.reply_mention_failures,
                        "state_summary": summarize_state_diff(seed_state, final_state),
                    }
                else:
                    diff_info = {
                        "passed": False,
                        "failure_cause": "aborted" if rec.status == "aborted" else "provider_error",
                        "failure_detail": rec.error_type,
                        "mismatches": [rec.error_message] if rec.error_message else [],
                        "forbidden_actions_triggered": [],
                        "reply_mention_failures": [],
                        "state_summary": summarize_state_diff(seed_state, final_state),
                    }

        triage_key = f"{run_id or 'global'}::{name}"
        triage = self._triage_notes().get(triage_key)
        return {
            "filename": name,
            "run_id": run_id,
            "records": [record.model_dump(mode="json") for record in records],
            "state": state,
            "state_warning": state_warning,
            "task": task.model_dump(mode="json") if task else None,
            "diff": diff_info,
            "paired_twin_filename": twin_filename,
            "triage": triage,
        }

    def _synthesize_directory_manifest(self, run_dir: Path, run_id: str) -> dict[str, Any]:
        traj_files = sorted(run_dir.glob("*.jsonl"))
        models: set[str] = set()
        langs: set[str] = set()
        latest_date: str | None = None
        for file_path in traj_files:
            with contextlib.suppress(OSError, ValueError):
                recs = load_trajectory(file_path)
                for rec in recs:
                    models.add(rec.model_id)
                    langs.add(rec.lang)
                    if latest_date is None or rec.run_date > latest_date:
                        latest_date = rec.run_date
        return {
            "run_id": run_id,
            "status": "cli" if run_id == CLI_ROOT_RUN_ID else "legacy",
            "source": "cli" if run_id == CLI_ROOT_RUN_ID else "directory",
            "model_id": ", ".join(sorted(models)) if models else "(unknown)",
            "model_ids": sorted(models),
            "lang": ", ".join(sorted(langs)) if langs else "-",
            "langs": sorted(langs),
            "task_file": DEFAULT_PILOT_DATASET,
            "trajectory_count": len(traj_files),
            "started_at": latest_date,
        }

    def list_runs(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        root_trajectories = list(self.runs_root.glob("*.jsonl"))
        if root_trajectories:
            cli_manifest = self._synthesize_directory_manifest(self.runs_root, CLI_ROOT_RUN_ID)
            entries.append(cli_manifest)
            model_ids = cli_manifest.get("model_ids", [])
            if len(model_ids) > 1:
                for m_id in model_ids:
                    entries.append(
                        {
                            **cli_manifest,
                            "run_id": f"{CLI_MODEL_PREFIX}{m_id}",
                            "model_id": m_id,
                            "model_ids": [m_id],
                        }
                    )

        for path in sorted(self.runs_root.iterdir(), key=lambda item: item.name, reverse=True):
            if not path.is_dir():
                continue
            manifest_path = path / "manifest.json"
            if manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except OSError, json.JSONDecodeError:
                    manifest = self._synthesize_directory_manifest(path, path.name)
                    manifest["status"] = "manifest-error"
            else:
                manifest = self._synthesize_directory_manifest(path, path.name)
            entries.append(manifest)
        return entries[:100]

    def score_run(self, run_id: str, dataset: str | None = None) -> dict[str, Any]:
        run_dir, model_filter = self._split_run_id(run_id)
        selected = self._default_dataset_for_run(run_dir, dataset=dataset)
        report = score_trajectory_dir(run_dir, selected, seeds_dir=self.seeds_dir, recursive=False)
        records = [*report.runs, *report.error_runs, *report.aborted_runs]
        pass_at_1 = dict(report.pass_at_1_by_model_lang)
        status_counts = {
            k: v.model_dump(mode="json") for k, v in report.model_lang_status_counts.items()
        }
        if model_filter:
            records = [item for item in records if item.model_id == model_filter]
            prefix = f"{model_filter} ["
            pass_at_1 = {k: v for k, v in pass_at_1.items() if k.startswith(prefix)}
            status_counts = {k: v for k, v in status_counts.items() if k.startswith(prefix)}
        return {
            "run_id": run_id,
            "task_file": str(selected.relative_to(self.workspace)).replace("\\", "/"),
            "pass_at_1": pass_at_1,
            "fingerprint_warnings": report.fingerprint_warnings,
            "model_lang_status_counts": status_counts,
            "runs": [item.model_dump(mode="json") for item in records],
        }

    def build_report(self, run_id: str, dataset: str | None = None) -> Any:
        run_dir, model_filter = self._split_run_id(run_id)
        selected = self._default_dataset_for_run(run_dir, dataset=dataset)
        traj_mtimes = [p.stat().st_mtime for p in run_dir.glob("*.jsonl") if p.is_file()]
        stamp = max(traj_mtimes, default=0.0)
        task_sha = hashlib.sha256(selected.read_bytes()).hexdigest()
        cache_key = (run_id, task_sha, stamp)
        with self._lock:
            cached = self._report_cache.get(cache_key)
        if cached is not None:
            return cached
        report = generate_report(run_dir, selected, seeds_dir=self.seeds_dir)
        if model_filter:
            filtered_models = [m for m in report.models if m.model_id == model_filter]
            report = report.model_copy(
                update={
                    "model_ids": [m.model_id for m in filtered_models],
                    "models": filtered_models,
                }
            )
        with self._lock:
            if len(self._report_cache) >= 32:
                self._report_cache.clear()
            self._report_cache[cache_key] = report
        return report

    def compare_runs(
        self,
        left_id: str,
        right_id: str,
        dataset: str | None = None,
    ) -> dict[str, Any]:
        left = self.score_run(left_id, dataset=dataset)
        right = self.score_run(right_id, dataset=dataset)
        left_dir = self._run_path(left_id)
        right_dir = self._run_path(right_id)
        left_manifest_path = left_dir / "manifest.json"
        right_manifest_path = right_dir / "manifest.json"
        left_manifest = (
            json.loads(left_manifest_path.read_text(encoding="utf-8"))
            if left_manifest_path.is_file()
            else self._synthesize_directory_manifest(left_dir, left_id)
        )
        right_manifest = (
            json.loads(right_manifest_path.read_text(encoding="utf-8"))
            if right_manifest_path.is_file()
            else self._synthesize_directory_manifest(right_dir, right_id)
        )
        labels = sorted(set(left["pass_at_1"]) | set(right["pass_at_1"]))
        comparisons = [
            {
                "label": label,
                "left": left["pass_at_1"].get(label),
                "right": right["pass_at_1"].get(label),
                "difference": (
                    right["pass_at_1"][label] - left["pass_at_1"][label]
                    if label in left["pass_at_1"] and label in right["pass_at_1"]
                    else None
                ),
            }
            for label in labels
        ]
        left_by_key = {(r["task_id"], r["lang"], r["run_index"]): r for r in left["runs"]}
        right_by_key = {(r["task_id"], r["lang"], r["run_index"]): r for r in right["runs"]}
        flips: list[dict[str, Any]] = []
        for key in sorted(set(left_by_key) & set(right_by_key)):
            lr, rr = left_by_key[key], right_by_key[key]
            if lr["passed"] != rr["passed"]:
                flips.append(
                    {
                        "task_id": key[0],
                        "lang": key[1],
                        "run_index": key[2],
                        "left_passed": lr["passed"],
                        "right_passed": rr["passed"],
                        "left_cause": lr.get("failure_cause"),
                        "right_cause": rr.get("failure_cause"),
                    }
                )
        compare_fields = (
            "task_file",
            "task_file_sha256",
            "seed_file_sha256",
            "package_version",
            "harness_source_sha256",
            "model_id",
            "lang",
            "runs_per_task",
            "run_config",
        )
        changed_fields = [
            {"field": field, "left": left_manifest.get(field), "right": right_manifest.get(field)}
            for field in compare_fields
            if left_manifest.get(field) != right_manifest.get(field)
        ]
        return {
            "left": left_id,
            "right": right_id,
            "comparisons": comparisons,
            "changed_fields": changed_fields,
            "flips": flips,
        }

    def compare_matrix(
        self,
        run_ids: list[str] | None = None,
        dataset: str | None = None,
    ) -> dict[str, Any]:
        target_ids = run_ids or [entry["run_id"] for entry in self.list_runs()[:12]]
        rows: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for rid in target_ids:
            try:
                report = self.build_report(rid, dataset=dataset)
                for m in report.models:
                    hi = m.by_language.get("hinglish")
                    en = m.by_language.get("english")
                    causes: dict[str, int] = {}
                    for lang_counts in m.failure_causes.values():
                        for cause, cnt in lang_counts.items():
                            causes[cause] = causes.get(cause, 0) + cnt
                    dominant = max(causes.items(), key=lambda kv: kv[1])[0] if causes else None
                    rows.append(
                        {
                            "run_id": rid,
                            "model_id": m.model_id,
                            "ok_count": m.ok_count,
                            "error_count": m.error_count,
                            "aborted_count": m.aborted_count,
                            "cost_display": m.cost_display,
                            "hinglish_task_pass_rate": hi.task_pass_rate if hi else None,
                            "english_task_pass_rate": en.task_pass_rate if en else None,
                            "hinglish_per_run_rate": hi.per_run_pass_rate if hi else None,
                            "english_per_run_rate": en.per_run_pass_rate if en else None,
                            "hinglish_minus_english": m.paired.hinglish_minus_english,
                            "mcnemar_p_value": m.paired.mcnemar_p_value,
                            "n_paired": m.paired.n_paired,
                            "dominant_cause": dominant,
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append({"run_id": rid, "error": f"{type(exc).__name__}: {exc}"})
        return {"rows": rows, "errors": errors}

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        DashboardManager._atomic_write(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temp_path.write_text(content, encoding="utf-8")
        os.replace(temp_path, path)


class _DashboardHandler(BaseHTTPRequestHandler):
    manager: DashboardManager

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _is_local_request(self) -> bool:
        """Reject DNS-rebinding hosts and cross-origin browser requests."""
        host_header = self.headers.get("Host", "")
        try:
            host = urlparse(f"//{host_header}").hostname
        except ValueError:
            return False
        if host not in {"127.0.0.1", "localhost"}:
            return False

        origin = self.headers.get("Origin")
        if not origin:
            return True
        try:
            parsed_origin = urlparse(origin)
        except ValueError:
            return False
        return (
            parsed_origin.scheme == "http"
            and parsed_origin.hostname in {"127.0.0.1", "localhost"}
            and parsed_origin.netloc.casefold() == host_header.casefold()
        )

    def _send(
        self,
        status: int,
        content: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            (
                "default-src 'self'; connect-src 'self'; script-src 'self'; "
                "style-src 'self' 'unsafe-inline'; img-src 'self' data:"
            ),
        )
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(content)

    def _json(self, value: Any, status: int = 200) -> None:
        self._send(
            status,
            json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def _body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("Request body is empty or too large")
        decoded = json.loads(self.rfile.read(length))
        if not isinstance(decoded, dict):
            raise ValueError("Request body must be a JSON object")
        return decoded

    def _stream_run_events(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

        def write_snapshot(snap: dict[str, Any]) -> None:
            payload = json.dumps(snap, ensure_ascii=False, default=str)
            self.wfile.write(f"data: {payload}\n\n".encode())
            self.wfile.flush()

        try:
            snap = self.manager.run_snapshot()
            last_seq = int(snap.get("seq", 0))
            write_snapshot(snap)
            while not self.manager._shutting_down:
                next_seq, next_snap = self.manager.wait_for_snapshot_after(last_seq, timeout=15.0)
                if self.manager._shutting_down:
                    break
                if next_seq != last_seq:
                    last_seq = next_seq
                    write_snapshot(next_snap)
                else:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except BrokenPipeError, ConnectionResetError, OSError:
            return

    def do_GET(self) -> None:  # noqa: N802
        if not self._is_local_request():
            return self._json({"error": "Dashboard requests must use the local origin"}, status=403)
        request = urlparse(self.path)
        query = parse_qs(request.query)
        try:
            if request.path == "/":
                return self._send(200, get_app_html().encode("utf-8"), "text/html; charset=utf-8")
            if request.path.startswith("/assets/"):
                rel = request.path.removeprefix("/assets/")
                content, mime = load_dashboard_asset(rel)
                return self._send(200, content, mime)
            if request.path == "/docs/configuration.md":
                path = self.manager.workspace / "docs" / "configuration.md"
                if path.is_file():
                    return self._send(200, path.read_bytes(), "text/markdown; charset=utf-8")
                return self._json({"error": "Configuration guide not found"}, status=404)
            if request.path == "/api/health":
                return self._json({"ok": True, "version": __version__})
            if request.path == "/api/config":
                active_config = BenchmarkConfig.from_env()
                config = _public_run_config("dashboard", active_config)
                config.pop("model_id", None)
                for key in (
                    "anthropic_api_key",
                    "openai_api_key",
                    "google_api_key",
                    "openrouter_api_key",
                    "nvidia_api_key",
                ):
                    config[key.removesuffix("_api_key") + "_key_configured"] = bool(
                        getattr(active_config, key)
                    )
                return self._json(config)
            if request.path == "/api/catalog":
                from hinglish_bench.harness.models import MODEL_PRICING_USD_PER_1M

                config = BenchmarkConfig.from_env()
                pricing = dict(MODEL_PRICING_USD_PER_1M)
                pricing.update(config.model_pricing_usd_per_1m)
                catalog = [
                    {
                        "model_id": model_id,
                        "input_per_1m": rates[0],
                        "output_per_1m": rates[1],
                        "default_extra_params": config.extra_params_for_model(model_id),
                        "source": (
                            "environment override"
                            if model_id in config.model_pricing_usd_per_1m
                            else "repository estimate"
                        ),
                        "pricing_checked_at": (
                            None if model_id in config.model_pricing_usd_per_1m else "2026-12-06"
                        ),
                        "tool_calling_support": (
                            "harness integration available; verify the selected model"
                        ),
                    }
                    for model_id, rates in sorted(pricing.items())
                ]
                return self._json(
                    {
                        "models": catalog,
                        "source": (
                            "Repository token-pricing estimates; prices checked 2026-12-06. "
                            "Verify provider pricing before budgeting."
                        ),
                    }
                )
            if request.path == "/api/datasets":
                return self._json(self.manager.datasets())
            if request.path == "/api/coverage":
                return self._json(
                    self.manager.coverage(query.get("dataset", [DEFAULT_PILOT_DATASET])[0])
                )
            if request.path == "/api/run":
                return self._json(self.manager.run_snapshot())
            if request.path == "/api/run/stream":
                return self._stream_run_events()
            if request.path == "/api/runs":
                return self._json(self.manager.list_runs())
            if request.path == "/api/trajectory":
                return self._json(
                    self.manager.trajectory(
                        query.get("name", [""])[0],
                        query.get("run_id", [None])[0],
                        query.get("dataset", [None])[0],
                    )
                )
            if request.path == "/api/score":
                return self._json(
                    self.manager.score_run(
                        query.get("run_id", [""])[0],
                        query.get("dataset", [None])[0],
                    )
                )
            if request.path == "/api/compare":
                return self._json(
                    self.manager.compare_runs(
                        query.get("left", [""])[0],
                        query.get("right", [""])[0],
                        query.get("dataset", [None])[0],
                    )
                )
            if request.path == "/api/compare-matrix":
                raw_ids = query.get("run_ids", [""])[0]
                run_ids = [item.strip() for item in raw_ids.split(",") if item.strip()] or None
                return self._json(
                    self.manager.compare_matrix(run_ids, query.get("dataset", [None])[0])
                )
            if request.path == "/api/export.csv":
                score = self.manager.score_run(
                    query.get("run_id", [""])[0],
                    query.get("dataset", [None])[0],
                )
                stream = io.StringIO()
                writer = csv.writer(stream)
                writer.writerow(
                    [
                        "model_id",
                        "task_id",
                        "lang",
                        "run_index",
                        "status",
                        "passed",
                        "failure_cause",
                        "failure_detail",
                        "reply_mentions_only_failure",
                        "latency_seconds",
                        "model_seconds",
                        "retry_count",
                        "wait_seconds",
                        "retry_wait_seconds",
                        "pacing_wait_seconds",
                        "paused_seconds",
                    ]
                )
                for row in score["runs"]:
                    writer.writerow(
                        [
                            row.get("model_id"),
                            row.get("task_id"),
                            row.get("lang"),
                            row.get("run_index"),
                            row.get("status"),
                            row.get("passed"),
                            row.get("failure_cause"),
                            row.get("failure_detail"),
                            row.get("reply_mentions_only_failure"),
                            row.get("latency_seconds"),
                            row.get("model_seconds"),
                            row.get("retry_count"),
                            row.get("wait_seconds"),
                            row.get("retry_wait_seconds"),
                            row.get("pacing_wait_seconds"),
                            row.get("paused_seconds"),
                        ]
                    )
                return self._send(
                    200,
                    stream.getvalue().encode("utf-8"),
                    "text/csv; charset=utf-8",
                    extra_headers={
                        "Content-Disposition": 'attachment; filename="benchmark-results.csv"'
                    },
                )
            if request.path == "/api/export.redacted":
                score = self.manager.score_run(
                    query.get("run_id", [""])[0],
                    query.get("dataset", [None])[0],
                )
                redacted: dict[str, Any] = {
                    "run_id": score["run_id"],
                    "task_file": score["task_file"],
                    "task_file_sha256": hashlib.sha256(
                        self.manager._data_path(score["task_file"]).read_bytes()
                    ).hexdigest(),
                    "task_pass_rate": score["pass_at_1"],
                    "pass_at_1": score["pass_at_1"],
                    "counts": {
                        "ok": sum(1 for row in score["runs"] if row["status"] == "ok"),
                        "error": sum(1 for row in score["runs"] if row["status"] == "error"),
                        "aborted": sum(1 for row in score["runs"] if row["status"] == "aborted"),
                    },
                    "failures_by_cause": {},
                }
                for row in score["runs"]:
                    cause = row.get("failure_cause")
                    if cause:
                        redacted["failures_by_cause"][cause] = (
                            redacted["failures_by_cause"].get(cause, 0) + 1
                        )
                return self._json(redacted)
            if request.path == "/api/export.tasks":
                dataset = self.manager._data_path(query.get("dataset", [""])[0])
                return self._send(
                    200,
                    dataset.read_bytes(),
                    "application/x-ndjson; charset=utf-8",
                    extra_headers={"Content-Disposition": 'attachment; filename="tasks.jsonl"'},
                )
            if request.path == "/api/export.manifest.json":
                run_id = query.get("run_id", [""])[0]
                run_dir = self.manager._run_path(run_id)
                manifest_path = run_dir / "manifest.json"
                if manifest_path.is_file():
                    content = manifest_path.read_bytes()
                else:
                    synth = self.manager._synthesize_directory_manifest(run_dir, run_id)
                    content = (json.dumps(synth, indent=2) + "\n").encode("utf-8")
                return self._send(
                    200,
                    content,
                    "application/json; charset=utf-8",
                    extra_headers={
                        "Content-Disposition": 'attachment; filename="run-manifest.json"'
                    },
                )
            if request.path == "/api/export.trajectory.zip":
                run_id = query.get("run_id", [""])[0]
                name = query.get("name", [""])[0]
                trajectory_path = self.manager._resolve_trajectory_file(name, run_id=run_id or None)
                state_path = trajectory_path.with_suffix(".state.json").resolve()
                bundle = io.BytesIO()
                with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    archive.write(trajectory_path, arcname=trajectory_path.name)
                    if state_path.is_file():
                        if not state_path.is_relative_to(trajectory_path.parent.resolve()):
                            raise ValueError("State dump path escapes the selected run directory")
                        archive.write(state_path, arcname=state_path.name)
                return self._send(
                    200,
                    bundle.getvalue(),
                    "application/zip",
                    extra_headers={
                        "Content-Disposition": 'attachment; filename="trajectory-bundle.zip"'
                    },
                )
            if request.path == "/api/report":
                report = self.manager.build_report(
                    query.get("run_id", [""])[0],
                    query.get("dataset", [None])[0],
                )
                return self._json(report.model_dump(mode="json"))
            if request.path in {"/api/export.report.md", "/api/export.report.json"}:
                report = self.manager.build_report(
                    query.get("run_id", [""])[0],
                    query.get("dataset", [None])[0],
                )
                if request.path.endswith(".md"):
                    content = (format_report_markdown(report) + "\n").encode("utf-8")
                    return self._send(
                        200,
                        content,
                        "text/markdown; charset=utf-8",
                        extra_headers={
                            "Content-Disposition": 'attachment; filename="benchmark-report.md"'
                        },
                    )
                return self._send(
                    200,
                    (report.model_dump_json(indent=2) + "\n").encode("utf-8"),
                    "application/json; charset=utf-8",
                    extra_headers={
                        "Content-Disposition": 'attachment; filename="benchmark-report.json"'
                    },
                )
            self._json({"error": "Not found"}, status=404)
        except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, status=400)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    def do_POST(self) -> None:  # noqa: N802
        if not self._is_local_request():
            return self._json({"error": "Dashboard requests must use the local origin"}, status=403)
        try:
            body = self._body()
            request = urlparse(self.path)
            if request.path == "/api/run":
                return self._json(self.manager.start_run(body), status=202)
            if request.path == "/api/run/control":
                return self._json(self.manager.control_run(str(body.get("action", ""))))
            if request.path == "/api/tasks/validate":
                return self._validate_tasks(body)
            if request.path == "/api/tasks/replay":
                return self._replay_task(body)
            if request.path == "/api/tasks/replay-preview":
                task_obj = body.get("task", body)
                if not isinstance(task_obj, dict):
                    raise ValueError("Provide a task object")
                return self._json(self.manager.replay_task_preview(task_obj))
            if request.path == "/api/tasks/save":
                return self._json(self.manager.save_task(body))
            if request.path == "/api/tasks/import":
                filename = str(body.get("filename", "tasks.jsonl"))
                content = body.get("jsonl")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Provide non-empty JSONL content")
                with tempfile.TemporaryDirectory() as temp_dir:
                    temp_file = Path(temp_dir) / "import.jsonl"
                    temp_file.write_text(content, encoding="utf-8")
                    task_count, errors = validate_tasks_file(
                        temp_file, seeds_dir=self.manager.seeds_dir
                    )
                if errors:
                    raise ValueError("Import preflight failed: " + "; ".join(errors))
                if task_count == 0:
                    raise ValueError("Import file contains no benchmark tasks")
                raw_stem = Path(filename).stem.casefold()
                safe_stem = (
                    "".join(
                        character if character.isalnum() or character in "-_" else "-"
                        for character in raw_stem
                    ).strip("-_")[:60]
                    or "dataset"
                )
                digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:10]
                relative = f"data/authoring/imports/{safe_stem}-{digest}.jsonl"
                destination = (self.manager.workspace / relative).resolve()
                if not destination.is_relative_to(self.manager.data_root):
                    raise ValueError("Import destination escapes the data directory")
                DashboardManager._atomic_write(destination, content.rstrip() + "\n")
                return self._json(
                    {"dataset": relative, "task_count": task_count, "imported": True},
                    status=201,
                )
            if request.path == "/api/tasks/review":
                return self._json(self.manager.review_task(body))
            if request.path == "/api/trajectory/triage":
                return self._json(self.manager.save_triage(body))
            self._json({"error": "Not found"}, status=404)
        except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, status=400)
        except RuntimeError as exc:
            self._json({"error": str(exc)}, status=409)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    def _validate_tasks(self, body: dict[str, Any]) -> None:
        task_obj = body.get("task")
        if task_obj is None and isinstance(body.get("task_json"), str):
            task_obj = json.loads(body["task_json"])
        if task_obj is None and isinstance(body.get("tasks"), list):
            task_objects = body["tasks"]
        else:
            task_objects = [task_obj]
        if not task_objects or any(not isinstance(item, dict) for item in task_objects):
            raise ValueError("Provide a task object or a list of task objects")
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_file = Path(temp_dir) / "tasks.jsonl"
            temp_file.write_text(
                "\n".join(json.dumps(item, ensure_ascii=False) for item in task_objects) + "\n",
                encoding="utf-8",
            )
            count, errors = validate_tasks_file(temp_file, seeds_dir=self.manager.seeds_dir)
        self._json({"valid": not errors, "task_count": count, "errors": errors})

    def _replay_task(self, body: dict[str, Any]) -> None:
        task_obj = body.get("task")
        if task_obj is None and isinstance(body.get("task_json"), str):
            task_obj = json.loads(body["task_json"])
        if not isinstance(task_obj, dict):
            raise ValueError("Provide a task object or task_json")
        task = Task.model_validate(task_obj)
        errors = _validate_task_references(task, seeds_dir=self.manager.seeds_dir)
        if errors:
            raise ValueError("; ".join(errors))
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_file = Path(temp_dir) / "task.jsonl"
            temp_file.write_text(task.model_dump_json() + "\n", encoding="utf-8")
            results = replay_gold_tasks(temp_file, seeds_dir=self.manager.seeds_dir)
        self._json({"results": [item.model_dump(mode="json") for item in results]})


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8787,
    workspace: Path | None = None,
) -> tuple[_Server, DashboardManager]:
    """Create a configured loopback HTTP dashboard server (usable in tests with port=0)."""
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("The dashboard only binds to loopback for local access")
    manager = DashboardManager(workspace=workspace)

    class Handler(_DashboardHandler):
        pass

    Handler.manager = manager
    server = _Server((host, port), Handler)
    return server, manager


def serve_dashboard(host: str = "127.0.0.1", port: int = 8787) -> None:
    """Serve the dashboard on the requested local HTTP address until interrupted."""
    server, manager = create_dashboard_server(host=host, port=port)
    print(f"hinglish-bench dashboard: http://{host}:{port}")
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        manager.close()
        if manager.run_snapshot().get("status") in {"running", "paused"}:
            with contextlib.suppress(RuntimeError):
                manager.control_run("cancel")
        if manager._thread is not None:
            manager._thread.join(timeout=10)
        server.server_close()
