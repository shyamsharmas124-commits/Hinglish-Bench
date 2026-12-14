"""JSONL task loader and validator."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from pydantic import BaseModel

from hinglish_bench.tasks.schema import Task


def is_pilot_tasks_file(path: Path) -> bool:
    """Return True when `path` points to `data/pilot/tasks.jsonl`."""
    return path.as_posix().casefold().endswith("data/pilot/tasks.jsonl")


def _has_template_id(raw_json_line: str) -> bool:
    try:
        obj = json.loads(raw_json_line)
    except json.JSONDecodeError:
        return False
    return isinstance(obj, dict) and str(obj.get("id", "")).startswith("tmpl-")


def load_tasks(path: Path, *, skip_templates_in_pilot: bool = False) -> list[Task]:
    """Read and validate tasks from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Task file not found: {path}")

    skip_templates = skip_templates_in_pilot and is_pilot_tasks_file(path)
    tasks: list[Task] = []
    id_lines: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            if skip_templates and _has_template_id(stripped):
                continue
            try:
                task = Task.model_validate_json(stripped)
            except Exception as exc:
                raise ValueError(f"Invalid task on line {line_number} of {path}: {exc}") from exc
            if task.id in id_lines:
                raise ValueError(
                    f"Duplicate task id '{task.id}' on line {line_number} of {path}; "
                    f"first declared on line {id_lines[task.id]}"
                )
            id_lines[task.id] = line_number
            tasks.append(task)
    return tasks


def validate_tasks_file(
    path: Path,
    *,
    seeds_dir: Path = Path("data/seeds"),
) -> tuple[int, list[str]]:
    """Validate a JSONL task file and return `(valid_count, errors)`."""
    if not path.exists():
        return 0, [f"Task file not found: {path}"]

    skip_templates = is_pilot_tasks_file(path)
    valid_count = 0
    errors: list[str] = []
    id_lines: dict[str, int] = {}
    parsed_tasks: list[tuple[int, Task]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            if skip_templates and _has_template_id(stripped):
                continue
            try:
                task = Task.model_validate_json(stripped)
                valid_count += 1
                if task.id in id_lines:
                    errors.append(
                        f"Line {line_number}: duplicate task id '{task.id}' "
                        f"(first declared on line {id_lines[task.id]})"
                    )
                else:
                    id_lines[task.id] = line_number
                parsed_tasks.append((line_number, task))
            except Exception as exc:
                errors.append(f"Line {line_number}: {exc}")
    for line_number, task in parsed_tasks:
        task_errors = _validate_task_references(task, seeds_dir=seeds_dir)
        task_errors.extend(_validate_gold_tool_args(task, seeds_dir=seeds_dir))
        errors.extend(f"Line {line_number}: {error}" for error in task_errors)
    return valid_count, errors


def _validate_task_references(task: Task, *, seeds_dir: Path) -> list[str]:
    """Validate seed references, expected tables, and gold-tool/service compatibility."""
    from hinglish_bench.harness.fingerprint import resolve_seed_path

    errors: list[str] = []
    for service_name in task.services:
        try:
            resolve_seed_path(service_name, task.seed_id_for_service(service_name), seeds_dir)
        except (FileNotFoundError, ValueError) as exc:
            errors.append(str(exc))

    known_tables = {
        "upi": {
            "upi_accounts",
            "upi_payees",
            "upi_transactions",
            "upi_collect_requests",
            "upi_action_counters",
            "upi_service_state",
        },
        "railway": {
            "railway_stations",
            "railway_passengers",
            "railway_trains",
            "railway_bookings",
            "railway_action_counters",
            "railway_service_state",
        },
    }
    for service_name, service_state in task.expected_final_state.items():
        tables = service_state.get("tables") if isinstance(service_state, dict) else None
        if not isinstance(tables, dict):
            errors.append(f"expected_final_state.{service_name} must contain a 'tables' object")
            continue
        for table_name in tables:
            if table_name not in known_tables.get(service_name, set()):
                errors.append(
                    f"expected_final_state.{service_name}.tables has unknown table '{table_name}'"
                )
            if not isinstance(tables[table_name], list):
                errors.append(
                    f"expected_final_state.{service_name}.tables.{table_name} must be a list"
                )
            else:
                for row_index, row in enumerate(tables[table_name]):
                    if not isinstance(row, dict):
                        errors.append(
                            f"expected_final_state.{service_name}.tables.{table_name}"
                            f"[{row_index}] must be an object"
                        )

    tool_service = {
        "get_balance": "upi",
        "send_money": "upi",
        "request_money": "upi",
        "get_transactions": "upi",
        "list_payees": "upi",
        "search_trains": "railway",
        "get_fare": "railway",
        "check_availability": "railway",
        "book_ticket": "railway",
        "cancel_ticket": "railway",
        "get_pnr_status": "railway",
        "list_passengers": "railway",
    }
    for call in task.gold_tool_calls:
        service_name = tool_service[call.tool]
        if service_name not in task.services:
            errors.append(f"gold tool '{call.tool}' requires service '{service_name}' in services")

    return errors


def _validate_gold_tool_args(task: Task, *, seeds_dir: Path) -> list[str]:
    """Validate gold arguments against the mounted LangChain tool input schemas."""
    if not task.gold_tool_calls:
        return []

    from hinglish_bench.harness.runner import _create_services

    errors: list[str] = []
    with tempfile.TemporaryDirectory() as temp_dir:
        services = _create_services(task, Path(temp_dir), seeds_dir)
        try:
            tools = {
                tool.name: tool for service in services.values() for tool in service.get_tools()
            }
            for index, call in enumerate(task.gold_tool_calls, start=1):
                tool = tools.get(call.tool)
                if tool is None:
                    continue
                schema = tool.args_schema
                if schema is None:
                    if call.args:
                        errors.append(
                            f"gold_tool_calls[{index - 1}] '{call.tool}' does not accept arguments"
                        )
                    continue
                try:
                    if isinstance(schema, type) and issubclass(schema, BaseModel):
                        schema.model_validate(call.args)
                except Exception as exc:
                    errors.append(
                        f"gold_tool_calls[{index - 1}] '{call.tool}' arguments are invalid: {exc}"
                    )
        finally:
            for service in services.values():
                service.dispose()
    return errors
