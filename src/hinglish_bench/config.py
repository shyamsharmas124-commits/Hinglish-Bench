"""Configuration and environment loading for hinglish-bench."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

DEFAULT_MODEL_TIMEOUTS: dict[str, float] = {}
DEFAULT_MODEL_EXTRA_PARAMS: dict[str, dict[str, Any]] = {
    "nvidia/nemotron-3.5-bolt-e4b": {"chat_template_kwargs": {"enable_thinking": False}},
}


class BenchmarkConfig(BaseModel):
    """Runtime configuration loaded from environment variables and defaults."""

    temperature: float = Field(default=0.0, ge=0.0, le=0.0)
    max_steps: int = Field(default=15, ge=1)
    budget_cap_usd: float = Field(default=5.0, ge=0.0)
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)
    model_timeouts: dict[str, float] = Field(
        default_factory=lambda: dict(DEFAULT_MODEL_TIMEOUTS),
    )
    model_extra_params: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: copy.deepcopy(DEFAULT_MODEL_EXTRA_PARAMS),
    )
    model_pricing_usd_per_1m: dict[str, tuple[float, float]] = Field(default_factory=dict)
    max_requests_per_minute: float = Field(default=30.0, ge=0.0)
    max_retries: int = Field(default=2, ge=0)
    retry_base_wait_seconds: float = Field(default=1.0, ge=0.0)
    rate_limit_max_retries: int = Field(default=5, ge=0)
    rate_limit_base_wait_seconds: float = Field(default=5.0, ge=0.0)
    rate_limit_max_wait_seconds: float = Field(default=60.0, ge=0.0)
    circuit_breaker_threshold: int = Field(default=3, ge=1)
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    google_api_key: str | None = None
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    nvidia_api_key: str | None = None
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    @field_validator("model_timeouts")
    @classmethod
    def validate_model_timeouts(cls, values: dict[str, float]) -> dict[str, float]:
        """Require finite, positive timeout overrides."""
        if any(not math.isfinite(value) or value <= 0 for value in values.values()):
            raise ValueError("model timeout overrides must be finite positive seconds")
        return values

    @field_validator("model_pricing_usd_per_1m")
    @classmethod
    def validate_model_pricing(
        cls, values: dict[str, tuple[float, float]]
    ) -> dict[str, tuple[float, float]]:
        """Require non-negative finite input/output prices per million tokens."""
        for model_id, rates in values.items():
            if len(rates) != 2 or any(not math.isfinite(rate) or rate < 0 for rate in rates):
                raise ValueError(f"invalid pricing rates for model {model_id!r}")
        return values

    def timeout_for_model(self, model_name: str) -> float:
        """Return per-model timeout override if configured, else `request_timeout_seconds`."""
        if model_name in self.model_timeouts:
            return self.model_timeouts[model_name]
        bare_id = (
            model_name.split(":", 1)[1]
            if model_name.lower().startswith("nvidia:")
            else model_name.split("/", 1)[-1]
        )
        if bare_id in self.model_timeouts:
            return self.model_timeouts[bare_id]
        return self.request_timeout_seconds

    def extra_params_for_model(self, model_name: str) -> dict[str, Any]:
        """Return per-model extra request params (`extra_body`), or `{}` if unconfigured."""
        if model_name in self.model_extra_params:
            return copy.deepcopy(self.model_extra_params[model_name])
        bare_id = (
            model_name.split(":", 1)[1]
            if model_name.lower().startswith("nvidia:")
            else model_name.split("/", 1)[-1]
        )
        if bare_id in self.model_extra_params:
            return copy.deepcopy(self.model_extra_params[bare_id])
        return {}

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> BenchmarkConfig:
        """Load configuration from a `.env` file and process environment."""
        dotenv_target = env_file if env_file is not None else Path(".env")
        if dotenv_target.exists():
            load_dotenv(dotenv_path=dotenv_target)
        budget_raw = os.getenv("HINGLISH_BENCH_BUDGET_CAP_USD", "5.0")
        max_steps_raw = os.getenv("HINGLISH_BENCH_MAX_STEPS", "15")
        timeout_raw = os.getenv("HINGLISH_BENCH_REQUEST_TIMEOUT_SECONDS", "60.0")
        rpm_raw = os.getenv("HINGLISH_BENCH_MAX_REQUESTS_PER_MINUTE", "30.0")
        max_retries_raw = os.getenv("HINGLISH_BENCH_MAX_RETRIES", "2")
        retry_base_wait_raw = os.getenv("HINGLISH_BENCH_RETRY_BASE_WAIT_SECONDS", "1.0")
        rate_limit_retries_raw = os.getenv("HINGLISH_BENCH_RATE_LIMIT_MAX_RETRIES", "5")
        rate_limit_base_raw = os.getenv("HINGLISH_BENCH_RATE_LIMIT_BASE_WAIT_SECONDS", "5.0")
        rate_limit_cap_raw = os.getenv("HINGLISH_BENCH_RATE_LIMIT_MAX_WAIT_SECONDS", "60.0")
        circuit_raw = os.getenv("HINGLISH_BENCH_CIRCUIT_BREAKER_THRESHOLD", "3")
        model_timeouts_raw = os.getenv("HINGLISH_BENCH_MODEL_TIMEOUTS", "")
        model_timeouts = dict(DEFAULT_MODEL_TIMEOUTS)
        if model_timeouts_raw.strip():
            parsed_timeouts = json.loads(model_timeouts_raw)
            if isinstance(parsed_timeouts, dict):
                model_timeouts.update({str(k): float(v) for k, v in parsed_timeouts.items()})
        model_extra_raw = os.getenv("HINGLISH_BENCH_MODEL_EXTRA_PARAMS", "")
        model_extra_params = copy.deepcopy(DEFAULT_MODEL_EXTRA_PARAMS)
        if model_extra_raw.strip():
            parsed_extra = json.loads(model_extra_raw)
            if isinstance(parsed_extra, dict):
                for key, val in parsed_extra.items():
                    if isinstance(val, dict):
                        model_extra_params[str(key)] = val
        pricing_raw = os.getenv("HINGLISH_BENCH_MODEL_PRICING_USD_PER_1M", "")
        model_pricing: dict[str, tuple[float, float]] = {}
        if pricing_raw.strip():
            parsed_pricing = json.loads(pricing_raw)
            if isinstance(parsed_pricing, dict):
                for key, rates in parsed_pricing.items():
                    if isinstance(rates, dict):
                        input_rate = rates.get("input_per_1m")
                        output_rate = rates.get("output_per_1m")
                    elif isinstance(rates, list) and len(rates) == 2:
                        input_rate, output_rate = rates
                    else:
                        raise ValueError(
                            "model pricing entries must be [input, output] arrays or objects"
                        )
                    model_pricing[str(key)] = (float(input_rate), float(output_rate))
        return cls(
            max_steps=int(max_steps_raw),
            budget_cap_usd=float(budget_raw),
            request_timeout_seconds=float(timeout_raw),
            model_timeouts=model_timeouts,
            model_extra_params=model_extra_params,
            model_pricing_usd_per_1m=model_pricing,
            max_requests_per_minute=float(rpm_raw),
            max_retries=int(max_retries_raw),
            retry_base_wait_seconds=float(retry_base_wait_raw),
            rate_limit_max_retries=int(rate_limit_retries_raw),
            rate_limit_base_wait_seconds=float(rate_limit_base_raw),
            rate_limit_max_wait_seconds=float(rate_limit_cap_raw),
            circuit_breaker_threshold=int(circuit_raw),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            google_api_key=os.getenv("GOOGLE_API_KEY") or None,
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
            openrouter_base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            nvidia_api_key=os.getenv("NVIDIA_API_KEY") or None,
            nvidia_base_url=os.getenv(
                "NVIDIA_BASE_URL",
                "https://integrate.api.nvidia.com/v1",
            ),
        )
