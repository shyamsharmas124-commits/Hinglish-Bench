"""JSONL task loader and validator."""

from __future__ import annotations

import json
from pathlib import Path

from hinglish_bench.tasks.schema import Task


def is_pilot_tasks_file(path: Path) -> bool:
    """Return True when `path` points to `data/pilot/tasks.jsonl`."""
    return path.as_posix().endswith("data/pilot/tasks.jsonl")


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
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            if skip_templates and _has_template_id(stripped):
                continue
            try:
                tasks.append(Task.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Invalid task on line {line_number} of {path}: {exc}") from exc
    return tasks


def validate_tasks_file(path: Path) -> tuple[int, list[str]]:
    """Validate a JSONL task file and return `(valid_count, errors)`."""
    if not path.exists():
        return 0, [f"Task file not found: {path}"]

    skip_templates = is_pilot_tasks_file(path)
    valid_count = 0
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            if skip_templates and _has_template_id(stripped):
                continue
            try:
                Task.model_validate_json(stripped)
                valid_count += 1
            except Exception as exc:
                errors.append(f"Line {line_number}: {exc}")
    return valid_count, errors
