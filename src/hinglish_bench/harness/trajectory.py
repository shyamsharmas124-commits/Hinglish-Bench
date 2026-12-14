"""JSONL trajectory writer and reader for benchmark runs."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from hinglish_bench.services.base import IST

Language = Literal["hinglish", "english"]
RunStatus = Literal["ok", "error", "aborted"]


class ModelCallTiming(BaseModel):
    """Timing and retry telemetry for a single model invocation step."""

    step: int = Field(ge=0)
    model_seconds: float = Field(ge=0.0)
    retries: int = Field(default=0, ge=0)
    wait_seconds: float = Field(default=0.0, ge=0.0)
    retry_wait_seconds: float = Field(default=0.0, ge=0.0)
    pacing_wait_seconds: float = Field(default=0.0, ge=0.0)
    paused_seconds: float = Field(default=0.0, ge=0.0)


class TrajectoryRecord(BaseModel):
    """Serializable audit record for one `(model, task, lang, run)` execution."""

    model_id: str
    task_id: str
    lang: Language = "hinglish"
    run_index: int = Field(ge=0)
    run_date: str = Field(default_factory=lambda: datetime.now(IST).isoformat())
    run_fingerprint: str | None = None
    status: RunStatus = "ok"
    error_type: str | None = None
    error_message: str | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    model_calls: list[ModelCallTiming] = Field(default_factory=list)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_seconds: float = Field(default=0.0, ge=0.0)
    model_seconds: float = Field(default=0.0, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    wait_seconds: float = Field(default=0.0, ge=0.0)
    retry_wait_seconds: float = Field(default=0.0, ge=0.0)
    pacing_wait_seconds: float = Field(default=0.0, ge=0.0)
    paused_seconds: float = Field(default=0.0, ge=0.0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    cost_known: bool = True
    cost_note: str | None = None
    model_params: dict[str, Any] = Field(default_factory=dict)
    run_config: dict[str, Any] = Field(default_factory=dict)
    temperature_applied: bool = True
    terminated_reason: str | None = None


class StateDumpRecord(BaseModel):
    """Initial seed state and final SQLite state snapshot stored alongside a trajectory."""

    model_id: str
    task_id: str
    lang: Language
    run_index: int = Field(ge=0)
    run_fingerprint: str | None = None
    seed_state: dict[str, Any]
    final_state: dict[str, Any]


def write_trajectory(
    record: TrajectoryRecord,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> None:
    """Write a `TrajectoryRecord` as a JSONL line (append or overwrite)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        temp_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
        temp_path.write_text(record.model_dump_json() + "\n", encoding="utf-8")
        os.replace(temp_path, output_path)
    else:
        with output_path.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")


def write_state_dump(record: StateDumpRecord, output_path: Path) -> None:
    """Write the service seed/final state snapshot JSON alongside a trajectory file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    temp_path.write_text(
        json.dumps(record.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temp_path, output_path)


def load_trajectory(path: Path) -> list[TrajectoryRecord]:
    """Read `TrajectoryRecord` entries from a `.jsonl` trajectory file."""
    records: list[TrajectoryRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(TrajectoryRecord.model_validate_json(stripped))
    return records
