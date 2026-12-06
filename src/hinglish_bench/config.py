"""Configuration and environment loading for hinglish-bench."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class BenchmarkConfig(BaseModel):
    """Runtime configuration loaded from environment variables and defaults."""

    temperature: float = Field(default=0.0, ge=0.0, le=0.0)
    max_steps: int = Field(default=15, ge=1)
    budget_cap_usd: float = Field(default=5.0, ge=0.0)
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    google_api_key: str | None = None
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> BenchmarkConfig:
        """Load configuration from a `.env` file and process environment."""
        dotenv_target = env_file if env_file is not None else Path(".env")
        if dotenv_target.exists():
            load_dotenv(dotenv_path=dotenv_target)
        budget_raw = os.getenv("HINGLISH_BENCH_BUDGET_CAP_USD", "5.0")
        max_steps_raw = os.getenv("HINGLISH_BENCH_MAX_STEPS", "15")
        return cls(
            max_steps=int(max_steps_raw),
            budget_cap_usd=float(budget_raw),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            google_api_key=os.getenv("GOOGLE_API_KEY") or None,
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
            openrouter_base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        )
