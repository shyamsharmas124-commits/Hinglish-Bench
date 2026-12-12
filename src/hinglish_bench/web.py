"""Local-first web dashboard for experiment runs and task review."""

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

from hinglish_bench import __version__
from hinglish_bench.config import BenchmarkConfig
from hinglish_bench.harness.control import RunControl
from hinglish_bench.harness.fingerprint import compute_source_hash, resolve_seed_path
from hinglish_bench.harness.runner import _public_run_config, run_benchmark
from hinglish_bench.harness.trajectory import load_trajectory
from hinglish_bench.scoring.state_diff import score_trajectory_dir
from hinglish_bench.tasks.loader import (
    _validate_task_references,
    load_tasks,
    validate_tasks_file,
)
from hinglish_bench.tasks.schema import MUTATING_TOOL_NAMES, Task
from hinglish_bench.web_assets import APP_CSS, APP_HTML, APP_JS

MAX_REQUEST_BYTES = 8 * 1024 * 1024


class DashboardManager:
    """Owns the active run and the filesystem roots exposed by the local dashboard."""

    def __init__(self, workspace: Path | None = None) -> None:
        self.workspace = (workspace or Path.cwd()).resolve()
        self.data_root = (self.workspace / "data").resolve()
        self.seeds_dir = (self.data_root / "seeds").resolve()
        self.runs_root = (self.workspace / "runs").resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._control: RunControl | None = None
        self._snapshot: dict[str, Any] = {"status": "idle", "events": []}
        self._events: list[dict[str, Any]] = []

    def _data_path(self, relative: str) -> Path:
        candidate = (self.workspace / relative).resolve()
        if not candidate.is_relative_to(self.data_root) or candidate.suffix.casefold() != ".jsonl":
            raise ValueError("Dataset must be a JSONL file inside the workspace data directory")
        if not candidate.is_file():
            raise FileNotFoundError(f"Dataset not found: {relative}")
        return candidate

    def _run_path(self, run_id: str) -> Path:
        if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError("Invalid run ID")
        candidate = (self.runs_root / run_id).resolve()
        if not candidate.is_relative_to(self.runs_root) or not candidate.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_id}")
        return candidate

    def _push(self, event: dict[str, Any]) -> None:
        entry = {"time": datetime.now().astimezone().isoformat(), **event}
        with self._lock:
            self._events.append(entry)
            self._events = self._events[-500:]
            self._snapshot["events"] = list(self._events)
            if event.get("event") in {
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
            if event.get("event") in {"run_completed", "run_skipped"}:
                self._snapshot["completed"] = event.get("completed", 0)
            if event.get("known_cost_usd") is not None:
                self._snapshot["known_cost_usd"] = event["known_cost_usd"]
            if event.get("event") == "budget_exceeded":
                self._snapshot["budget_exceeded"] = event

    def _log(self, message: str) -> None:
        self._push({"event": "log", "message": message})

    def start_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        dataset = self._data_path(str(payload.get("dataset", "data/pilot/tasks.jsonl")))
        if dataset.name.casefold() == "templates.jsonl":
            raise ValueError("Template collections are authoring examples, not runnable datasets")
        task_count, task_errors = validate_tasks_file(dataset, seeds_dir=self.seeds_dir)
        if task_errors:
            raise ValueError("Dataset preflight failed:\n" + "\n".join(task_errors))
        tasks = load_tasks(dataset, skip_templates_in_pilot=True)
        if any(task.id.startswith("tmpl-") for task in tasks):
            raise ValueError("Datasets containing template examples are not runnable")
        model_id = str(payload.get("model_id", "")).strip()
        if not model_id or len(model_id) > 200:
            raise ValueError("Enter a model ID (maximum 200 characters)")
        lang = str(payload.get("lang", "hinglish"))
        if lang not in {"hinglish", "english"}:
            raise ValueError("Language must be hinglish or english")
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
        budget = float(payload.get("budget_cap_usd", 5.0))
        if budget < 0 or budget != budget or budget == float("inf"):
            raise ValueError("Budget cap must be a finite non-negative number")
        extra_params_raw = str(payload.get("model_extra_params_json", "{}")).strip() or "{}"
        try:
            model_extra_params = json.loads(extra_params_raw)
        except json.JSONDecodeError as exc:
            raise ValueError("Model-specific request parameters must be valid JSON") from exc
        if not isinstance(model_extra_params, dict):
            raise ValueError("Model-specific request parameters must be a JSON object")

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("A dashboard run is already active")
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            run_id = f"dashboard-{stamp}-{uuid.uuid4().hex[:8]}"
            run_dir = self.runs_root / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            base_config = BenchmarkConfig.from_env()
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
                }
            )
            merged_extra_params = dict(config.model_extra_params)
            merged_extra_params[model_id] = model_extra_params
            config = config.model_copy(update={"model_extra_params": merged_extra_params})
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
                "lang": lang,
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
                "lang": lang,
                "started_at": manifest["started_at"],
                "total": task_count * runs,
                "completed": 0,
                "events": [],
                "manifest": manifest,
            }
            self._thread = threading.Thread(
                target=self._run_worker,
                args=(dataset, run_dir, run_id, model_id, lang, runs, config, self._control),
                name=f"hinglish-bench-{run_id}",
                daemon=True,
            )
            self._thread.start()
            return dict(self._snapshot)

    def _run_worker(
        self,
        dataset: Path,
        run_dir: Path,
        run_id: str,
        model_id: str,
        lang: str,
        runs: int,
        config: BenchmarkConfig,
        control: RunControl,
    ) -> None:
        try:
            paths = run_benchmark(
                task_file=dataset,
                model_name=model_id,
                runs=runs,
                lang=lang,  # type: ignore[arg-type]
                output_dir=run_dir,
                seeds_dir=self.seeds_dir,
                config=config,
                status_callback=self._log,
                progress_callback=self._push,
                control=control,
            )
            scored = (
                score_trajectory_dir(run_dir, dataset, seeds_dir=self.seeds_dir) if paths else None
            )
            errors = [
                item.model_dump(mode="json")
                for item in (
                    [
                        *(scored.runs if scored else []),
                        *(scored.error_runs if scored else []),
                        *(scored.aborted_runs if scored else []),
                    ]
                )
            ]
            final_status = "cancelled" if control.cancelled else "completed"
            if self._snapshot.get("budget_exceeded"):
                final_status = "partial_budget_cap"
            with self._lock:
                self._snapshot.update(
                    {
                        "status": final_status,
                        "completed_paths": len(paths),
                        "results": errors,
                        "pass_at_1": scored.pass_at_1_by_model_lang if scored else {},
                        "error_runs": len(scored.error_runs) if scored else 0,
                        "aborted_runs": len(scored.aborted_runs) if scored else 0,
                        "finished_at": datetime.now().astimezone().isoformat(),
                    }
                )
            manifest = dict(self._snapshot.get("manifest", {}))
            manifest.update(
                {
                    "status": final_status,
                    "finished_at": self._snapshot["finished_at"],
                    "trajectory_count": len(paths),
                }
            )
            if self._snapshot.get("budget_exceeded"):
                manifest["budget_exceeded"] = self._snapshot["budget_exceeded"]
            self._write_json(run_dir / "manifest.json", manifest)
            self._push({"event": "run_finished", "status": final_status, "run_id": run_id})
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._snapshot.update(
                    {
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "finished_at": datetime.now().astimezone().isoformat(),
                    }
                )
            manifest = dict(self._snapshot.get("manifest", {}))
            manifest.update(
                {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "finished_at": self._snapshot["finished_at"],
                }
            )
            self._write_json(run_dir / "manifest.json", manifest)
            self._log(f"Run failed: {type(exc).__name__}: {exc}")

    def control_run(self, action: str) -> dict[str, Any]:
        with self._lock:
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
            else:
                raise ValueError("Action must be pause, resume, or cancel")
            return dict(self._snapshot)

    def run_snapshot(self) -> dict[str, Any]:
        with self._lock:
            snapshot = dict(self._snapshot)
            snapshot["events"] = list(self._events)
            if self._control is not None:
                snapshot["paused"] = self._control.paused
                snapshot["cancel_requested"] = self._control.cancelled
            return snapshot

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

    def save_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        task = Task.model_validate(payload.get("task", payload))
        errors = _validate_task_references(task, seeds_dir=self.seeds_dir)
        if errors:
            raise ValueError("; ".join(errors))
        authoring_dir = self.data_root / "authoring"
        authoring_dir.mkdir(parents=True, exist_ok=True)
        task_file = authoring_dir / "tasks.jsonl"
        existing = load_tasks(task_file) if task_file.exists() else []
        replacement = {item.id: item for item in existing}
        replacement[task.id] = task
        rows = [
            item.model_dump_json()
            for item in sorted(replacement.values(), key=lambda item: item.id)
        ]
        self._atomic_write(task_file, "\n".join(rows) + "\n")
        self.review_task(
            {
                "task_id": task.id,
                "dataset": "data/authoring/tasks.jsonl",
                "status": "needs-review",
                "reviewer_id": task.reviewer_id,
                "notes": "Saved from task editor; awaiting independent review.",
            }
        )
        return {"task_id": task.id, "dataset": "data/authoring/tasks.jsonl", "saved": True}

    def review_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        task_id = str(payload.get("task_id", ""))
        status = str(payload.get("status", "needs-review"))
        reviewer_id = str(payload.get("reviewer_id", "")).strip()
        notes = str(payload.get("notes", ""))[:4000]
        if status not in {"draft", "needs-review", "approved", "rejected"}:
            raise ValueError("Review status must be draft, needs-review, approved, or rejected")
        dataset = payload.get("dataset")
        task = self.find_task(task_id, dataset=dataset)
        task_hash = hashlib.sha256(task.model_dump_json().encode("utf-8")).hexdigest()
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
            _, dataset_errors = validate_tasks_file(
                self._data_path(str(dataset)), seeds_dir=self.seeds_dir
            )
            if dataset_errors:
                raise ValueError("Dataset preflight failed: " + "; ".join(dataset_errors))
            errors = _validate_task_references(task, seeds_dir=self.seeds_dir)
            from hinglish_bench.tasks.loader import _validate_gold_tool_args

            errors.extend(_validate_gold_tool_args(task, seeds_dir=self.seeds_dir))
            if errors:
                raise ValueError("Task preflight failed: " + "; ".join(errors))
            from hinglish_bench.harness.runner import replay_gold_tasks

            with tempfile.TemporaryDirectory() as temp_dir:
                task_file = Path(temp_dir) / "task.jsonl"
                task_file.write_text(task.model_dump_json() + "\n", encoding="utf-8")
                replay = replay_gold_tasks(task_file, seeds_dir=self.seeds_dir)
            failed = [result for result in replay if not result.passed]
            if failed:
                reasons = [reason for result in failed for reason in result.reasons]
                raise ValueError("Gold replay failed: " + "; ".join(reasons))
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

    def trajectory(self, name: str, run_id: str | None = None) -> dict[str, Any]:
        if not name or Path(name).name != name or not name.endswith(".jsonl"):
            raise ValueError("Trajectory must be a JSONL filename")
        if run_id:
            run_dir = self._run_path(run_id)
            path = (run_dir / name).resolve()
            allowed_root = run_dir
        else:
            matches = [candidate for candidate in self.runs_root.rglob(name) if candidate.is_file()]
            if len(matches) > 1:
                raise ValueError("Trajectory name is ambiguous; include its run ID")
            path = matches[0].resolve() if matches else self.runs_root / name
            allowed_root = self.runs_root
        if not path.is_relative_to(allowed_root) or not path.is_file():
            raise FileNotFoundError(f"Trajectory not found: {name}")
        records = load_trajectory(path)
        state_path = path.with_suffix(".state.json")
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
        task = None
        if records:
            try:
                manifest_path = path.parent / "manifest.json"
                dataset = None
                if manifest_path.exists():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    dataset = manifest.get("task_file")
                task = self.find_task(records[-1].task_id, dataset=dataset).model_dump(mode="json")
            except FileNotFoundError:
                pass
        return {
            "filename": name,
            "records": [record.model_dump(mode="json") for record in records],
            "state": state,
            "task": task,
        }

    def list_runs(self) -> list[dict[str, Any]]:
        entries = []
        for path in sorted(self.runs_root.iterdir(), key=lambda item: item.name, reverse=True):
            if not path.is_dir():
                continue
            manifest_path = path / "manifest.json"
            if manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except OSError, json.JSONDecodeError:
                    manifest = {"run_id": path.name, "status": "manifest-error"}
            else:
                manifest = {"run_id": path.name, "status": "legacy"}
            entries.append(manifest)
        return entries[:100]

    def score_run(self, run_id: str, dataset: str | None = None) -> dict[str, Any]:
        run_dir = self._run_path(run_id)
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        selected = self._data_path(dataset or manifest["task_file"])
        report = score_trajectory_dir(run_dir, selected, seeds_dir=self.seeds_dir)
        records = [*report.runs, *report.error_runs, *report.aborted_runs]
        return {
            "run_id": run_id,
            "task_file": str(selected.relative_to(self.workspace)).replace("\\", "/"),
            "pass_at_1": report.pass_at_1_by_model_lang,
            "fingerprint_warnings": report.fingerprint_warnings,
            "runs": [item.model_dump(mode="json") for item in records],
        }

    def compare_runs(self, left_id: str, right_id: str) -> dict[str, Any]:
        left = self.score_run(left_id)
        right = self.score_run(right_id)
        left_manifest = json.loads(
            (self._run_path(left_id) / "manifest.json").read_text(encoding="utf-8")
        )
        right_manifest = json.loads(
            (self._run_path(right_id) / "manifest.json").read_text(encoding="utf-8")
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
        }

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

    def log_message(self, fmt: str, *args: Any) -> None:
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
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("Request body is empty or too large")
        decoded = json.loads(self.rfile.read(length))
        if not isinstance(decoded, dict):
            raise ValueError("Request body must be a JSON object")
        return decoded

    def do_GET(self) -> None:  # noqa: N802
        if not self._is_local_request():
            return self._json({"error": "Dashboard requests must use the local origin"}, status=403)
        request = urlparse(self.path)
        query = parse_qs(request.query)
        try:
            if request.path == "/":
                return self._send(200, APP_HTML.encode("utf-8"), "text/html; charset=utf-8")
            if request.path == "/assets/app.css":
                return self._send(200, APP_CSS.encode("utf-8"), "text/css; charset=utf-8")
            if request.path == "/assets/app.js":
                return self._send(200, APP_JS.encode("utf-8"), "text/javascript; charset=utf-8")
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
                    self.manager.coverage(query.get("dataset", ["data/pilot/tasks.jsonl"])[0])
                )
            if request.path == "/api/run":
                return self._json(self.manager.run_snapshot())
            if request.path == "/api/runs":
                return self._json(self.manager.list_runs())
            if request.path == "/api/trajectory":
                return self._json(
                    self.manager.trajectory(
                        query.get("name", [""])[0],
                        query.get("run_id", [None])[0],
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
                        query.get("left", [""])[0], query.get("right", [""])[0]
                    )
                )
            if request.path == "/api/export.csv":
                score = self.manager.score_run(query.get("run_id", [""])[0])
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
                        "latency_seconds",
                        "retry_count",
                        "wait_seconds",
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
                            row.get("latency_seconds"),
                            row.get("retry_count"),
                            row.get("wait_seconds"),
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
                score = self.manager.score_run(query.get("run_id", [""])[0])
                redacted = {
                    "run_id": score["run_id"],
                    "task_file_sha256": hashlib.sha256(
                        self.manager._data_path(score["task_file"]).read_bytes()
                    ).hexdigest(),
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
                return self._send(
                    200,
                    manifest_path.read_bytes(),
                    "application/json; charset=utf-8",
                    extra_headers={
                        "Content-Disposition": 'attachment; filename="run-manifest.json"'
                    },
                )
            if request.path == "/api/export.trajectory.zip":
                run_id = query.get("run_id", [""])[0]
                name = query.get("name", [""])[0]
                if not name or Path(name).name != name or not name.endswith(".jsonl"):
                    raise ValueError("Trajectory must be a JSONL filename")
                run_dir = self.manager._run_path(run_id)
                trajectory_path = (run_dir / name).resolve()
                if not trajectory_path.is_relative_to(run_dir) or not trajectory_path.is_file():
                    raise FileNotFoundError(f"Trajectory not found: {name}")
                state_path = trajectory_path.with_suffix(".state.json").resolve()
                bundle = io.BytesIO()
                with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    archive.write(trajectory_path, arcname=name)
                    if state_path.is_file():
                        if not state_path.is_relative_to(run_dir):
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
                from hinglish_bench.scoring.report import generate_report

                run_id = query.get("run_id", [""])[0]
                run_dir = self.manager._run_path(run_id)
                manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                task_file = self.manager._data_path(manifest["task_file"])
                report = generate_report(run_dir, task_file, seeds_dir=self.manager.seeds_dir)
                return self._json(report.model_dump(mode="json"))
            if request.path in {"/api/export.report.md", "/api/export.report.json"}:
                from hinglish_bench.scoring.report import (
                    format_report_markdown,
                    generate_report,
                )

                run_id = query.get("run_id", [""])[0]
                run_dir = self.manager._run_path(run_id)
                manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                task_file = self.manager._data_path(manifest["task_file"])
                report = generate_report(run_dir, task_file, seeds_dir=self.manager.seeds_dir)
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
        from hinglish_bench.harness.runner import replay_gold_tasks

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


def serve_dashboard(host: str = "127.0.0.1", port: int = 8787) -> None:
    """Serve the dashboard on the requested local HTTP address until interrupted."""
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("The dashboard only binds to loopback for local access")
    manager = DashboardManager()

    class Handler(_DashboardHandler):
        pass

    Handler.manager = manager
    server = _Server((host, port), Handler)
    print(f"hinglish-bench dashboard: http://{host}:{port}")
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        if manager.run_snapshot().get("status") in {"running", "paused"}:
            with contextlib.suppress(RuntimeError):
                manager.control_run("cancel")
        if manager._thread is not None:
            manager._thread.join(timeout=10)
        server.server_close()
