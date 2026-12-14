"""Deterministic run fingerprinting for skip-existing and stale-score checks."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool
from pydantic import BaseModel

from hinglish_bench import __version__
from hinglish_bench.harness.graph import SYSTEM_PROMPT_TEMPLATE
from hinglish_bench.services.railway.db import RailwayService
from hinglish_bench.services.upi.db import UpiService
from hinglish_bench.tasks.schema import ServiceName, Task

DEFAULT_SEEDS_DIR = Path("data/seeds")


def resolve_seed_path(service_name: ServiceName, seed_state_id: str, seeds_dir: Path) -> Path:
    """Locate the seed JSON file for `(service_name, seed_state_id)` inside `seeds_dir`."""
    candidates = [
        seeds_dir / f"{service_name}_{seed_state_id}.json",
        seeds_dir / f"{seed_state_id}.json"
        if seed_state_id.startswith(f"{service_name}_")
        else None,
    ]
    root = seeds_dir.resolve()
    for candidate in candidates:
        if candidate is None:
            continue
        resolved = candidate.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Seed path escapes seeds directory: {candidate}")
        if resolved.exists():
            return resolved
    raise FileNotFoundError(
        f"No seed file found for service '{service_name}' and seed_state_id '{seed_state_id}' "
        f"in {seeds_dir}"
    )


@lru_cache(maxsize=1)
def compute_source_hash() -> str:
    """Hash all Python implementation files that define this benchmark package."""
    package_root = Path(__file__).resolve().parents[1]
    source_hash = hashlib.sha256()
    for source_path in sorted(package_root.rglob("*.py")):
        relative_path = source_path.relative_to(package_root).as_posix()
        source_hash.update(relative_path.encode("utf-8"))
        source_hash.update(b"\0")
        source_hash.update(source_path.read_bytes())
        source_hash.update(b"\0")
    return source_hash.hexdigest()


def tools_for_services(
    service_names: Sequence[ServiceName],
    *,
    seed_state_id: str = "default",
    seed_state_ids: dict[ServiceName, str] | None = None,
    seeds_dir: Path = DEFAULT_SEEDS_DIR,
) -> list[BaseTool]:
    """Build LangChain tool definitions for `service_names` without touching SQLite on disk."""
    tools: list[BaseTool] = []
    for service_name in service_names:
        if service_name == "upi":
            svc = UpiService(db_path=Path("unused_upi.sqlite"))
        else:
            try:
                active_seed_id = (seed_state_ids or {}).get(service_name, seed_state_id)
                seed_path: Path | None = resolve_seed_path(service_name, active_seed_id, seeds_dir)
            except FileNotFoundError:
                seed_path = None
            svc = RailwayService(db_path=Path("unused_railway.sqlite"), seed_path=seed_path)
        tools.extend(svc.get_tools())
    return tools


def serialize_tool_schemas(tools: Sequence[BaseTool]) -> list[dict[str, Any]]:
    """Serialize tool names, descriptions, and JSON input schemas deterministically."""
    schemas: list[dict[str, Any]] = []
    for tool in tools:
        schema_cls = tool.get_input_schema()
        parameters = (
            schema_cls.model_json_schema()
            if isinstance(schema_cls, type) and issubclass(schema_cls, BaseModel)
            else {}
        )
        schemas.append(
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": parameters,
            }
        )
    return schemas


_FINGERPRINT_OPERATIONAL_RUN_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "model_id",
        "temperature",
        "package_version",
        "harness_source_sha256",
        "max_retries",
        "retry_base_wait_seconds",
        "rate_limit_max_retries",
        "rate_limit_base_wait_seconds",
        "rate_limit_max_wait_seconds",
        "max_requests_per_minute",
        "request_timeout_seconds",
        "circuit_breaker_threshold",
        "budget_cap_usd",
        "model_timeouts",
        "model_extra_params",
        "model_pricing_usd_per_1m",
        "anthropic_base_url",
        "openai_base_url",
        "google_base_url",
        "openrouter_base_url",
        "nvidia_base_url",
    }
)


def _normalize_run_config_for_fingerprint(run_config: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only semantic execution overrides in the fingerprint payload."""
    if not run_config:
        return {}
    normalized: dict[str, Any] = {}
    for key, value in run_config.items():
        if key in _FINGERPRINT_OPERATIONAL_RUN_CONFIG_KEYS:
            continue
        if key == "max_steps" and value == 15:
            continue
        normalized[key] = value
    return normalized


def compute_run_fingerprint(
    task: Task,
    *,
    seeds_dir: Path = DEFAULT_SEEDS_DIR,
    temperature: float | None = 0.0,
    model_params: dict[str, Any] | None = None,
    run_config: dict[str, Any] | None = None,
    tools: Sequence[BaseTool] | None = None,
    system_prompt_template: str = SYSTEM_PROMPT_TEMPLATE,
    package_version: str = __version__,
) -> str:
    """Return SHA-256 hex digest of task, prompt, tool schemas, seeds, temp, params, version."""
    active_tools = (
        list(tools)
        if tools is not None
        else tools_for_services(
            task.services,
            seed_state_id=task.seed_state_id,
            seed_state_ids=task.seed_state_ids,
            seeds_dir=seeds_dir,
        )
    )
    seed_contents = {
        service_name: resolve_seed_path(
            service_name, task.seed_id_for_service(service_name), seeds_dir
        ).read_text(encoding="utf-8")
        for service_name in task.services
    }
    payload = {
        "model_params": model_params or {},
        "package_version": package_version,
        "run_config": _normalize_run_config_for_fingerprint(run_config),
        "seed_files": seed_contents,
        "source_hash": compute_source_hash(),
        "system_prompt_template": system_prompt_template,
        "task": task.model_dump(mode="json"),
        "temperature": temperature,
        "tool_schemas": serialize_tool_schemas(active_tools),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
