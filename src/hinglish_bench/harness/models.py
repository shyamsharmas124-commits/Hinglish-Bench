"""Provider factory returning temperature-0 chat models without LiteLLM."""

from __future__ import annotations

import logging

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from hinglish_bench.config import BenchmarkConfig

logger = logging.getLogger(__name__)

"""Per-1M-token USD pricing (input_per_1m, output_per_1m), prices checked 2026-12-06."""
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (1.00, 5.00),
    "claude-sonnet-5-5": (3.00, 15.00),
    "claude-opus-5-5": (15.00, 75.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-3.8-flash": (0.15, 0.60),
}


def estimate_cost_usd(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
) -> tuple[float | None, bool]:
    """Return `(cost_usd, cost_known)`; logs a warning and returns `(None, False)` if unknown."""
    normalized = model_name.split("/", 1)[-1].lower()
    rates = MODEL_PRICING_USD_PER_1M.get(normalized)
    if rates is None:
        logger.warning(
            "Model '%s' is missing from MODEL_PRICING_USD_PER_1M; recording cost_known=False.",
            model_name,
        )
        return None, False
    in_rate, out_rate = rates
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 8), True


def is_temperature_rejection(exc: BaseException) -> bool:
    """Return True when a provider exception indicates `temperature` was rejected."""
    return "temperature" in str(exc).lower()


def strip_temperature(model: BaseChatModel) -> BaseChatModel:
    """Return a shallow copy of `model` with `temperature=None` so it is omitted on invoke."""
    if hasattr(model, "temperature"):
        return model.model_copy(update={"temperature": None})
    return model


def create_chat_model(
    model_name: str,
    config: BenchmarkConfig | None = None,
    *,
    include_temperature: bool = True,
) -> BaseChatModel:
    """Create a temperature-0 LangChain chat model from a `provider/model` or model ID."""
    cfg = config or BenchmarkConfig.from_env()

    if "/" in model_name:
        provider, model_id = model_name.split("/", 1)
    else:
        provider, model_id = _infer_provider(model_name), model_name

    provider_norm = provider.lower()
    temperature = cfg.temperature if include_temperature else None

    if provider_norm == "anthropic":
        if not cfg.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set in environment or .env")
        return ChatAnthropic(
            model_name=model_id,
            temperature=temperature,
            api_key=SecretStr(cfg.anthropic_api_key),
        )

    if provider_norm == "openai":
        if not cfg.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set in environment or .env")
        return ChatOpenAI(
            model=model_id,
            temperature=temperature,
            api_key=SecretStr(cfg.openai_api_key),
        )

    if provider_norm == "google":
        if not cfg.google_api_key:
            raise ValueError("GOOGLE_API_KEY is not set in environment or .env")
        return ChatGoogleGenerativeAI(
            model=model_id,
            temperature=temperature,
            google_api_key=cfg.google_api_key,
        )

    if provider_norm == "openrouter":
        if not cfg.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is not set in environment or .env")
        return ChatOpenAI(
            model=model_id,
            temperature=temperature,
            api_key=SecretStr(cfg.openrouter_api_key),
            base_url=cfg.openrouter_base_url,
        )

    raise ValueError(f"Unsupported model provider '{provider}' for model '{model_name}'")


def _infer_provider(model_name: str) -> str:
    lowered = model_name.lower()
    if lowered.startswith("claude"):
        return "anthropic"
    if lowered.startswith(("gpt", "o1", "o3", "o4")):
        return "openai"
    if lowered.startswith("gemini"):
        return "google"
    raise ValueError(
        f"Cannot infer provider from model '{model_name}'. "
        "Prefix with 'anthropic/', 'openai/', 'google/', or 'openrouter/'."
    )
