"""Provider factory returning temperature-0 chat models without LiteLLM."""

from __future__ import annotations

import logging
import re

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


NVIDIA_COST_NOTE = "free tier credits"


def parse_model_spec(model_name: str) -> tuple[str, str]:
    """Parse `<provider>:<slug>`, `<provider>/<model>`, or bare model name."""
    if model_name.lower().startswith("nvidia:"):
        provider, model_id = model_name.split(":", 1)
        return provider.lower(), model_id
    if "/" in model_name:
        provider, model_id = model_name.split("/", 1)
        return provider.lower(), model_id
    return _infer_provider(model_name), model_name


def cost_note_for_model(model_name: str) -> str | None:
    """Return an optional pricing note for `model_name` (e.g. NVIDIA free tier credits)."""
    if model_name.lower().startswith("nvidia:"):
        return NVIDIA_COST_NOTE
    return None


def estimate_cost_usd(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    pricing_overrides: dict[str, tuple[float, float]] | None = None,
) -> tuple[float | None, bool]:
    """Return known token cost using an optional user override before repository rates."""
    if model_name.lower().startswith("nvidia:"):
        return 0.0, False
    normalized = model_name.split("/")[-1].lower()
    overrides = pricing_overrides or {}
    rates = next(
        (
            value
            for key, value in overrides.items()
            if key.casefold() in {model_name.casefold(), normalized}
        ),
        MODEL_PRICING_USD_PER_1M.get(normalized),
    )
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


def extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Extract retry-after delay in seconds from exception attributes, headers, or text."""
    attr_val = getattr(exc, "retry_after", None)
    if isinstance(attr_val, int | float):
        return float(attr_val)

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None)
    if headers is not None and hasattr(headers, "items"):
        for header_name, raw in headers.items():
            if str(header_name).lower() == "retry-after":
                try:
                    return float(raw)
                except TypeError, ValueError:
                    pass

    text = str(exc)
    # Match Google RPC retryDelay ('54032s') or 'retry-after: 120s'
    delay_match = re.search(
        r"(?:retry[_-]?after|retrydelay)['\"\s:=]+(\d+(?:\.\d+)?)\s*(s|sec|seconds|m|min|minutes|h|hr|hours)?\b",
        text,
        re.IGNORECASE,
    )
    if delay_match:
        return _scale_duration(float(delay_match.group(1)), delay_match.group(2))

    # Match phrases like 'Please retry in 15h32.3s.' or 'retry in 90s'
    in_match = re.search(
        r"retry\s+in\s+(?:(\d+(?:\.\d+)?)h)?\s*(?:(\d+(?:\.\d+)?)m)?\s*(?:(\d+(?:\.\d+)?)s)?",
        text,
        re.IGNORECASE,
    )
    if in_match and any(in_match.groups()):
        hours = float(in_match.group(1) or 0.0)
        minutes = float(in_match.group(2) or 0.0)
        seconds = float(in_match.group(3) or 0.0)
        return hours * 3600.0 + minutes * 60.0 + seconds

    return None


def _scale_duration(value: float, unit: str | None) -> float:
    if not unit:
        return value
    u = unit.lower()
    if u.startswith("h"):
        return value * 3600.0
    if u.startswith("m"):
        return value * 60.0
    return value


def is_rate_limit_error(exc: BaseException) -> bool:
    """Return True when `exc` is a 429 / rate-limit / quota provider error."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code == 429:
        return True
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in msg
        for marker in (
            "429",
            "resource_exhausted",
            "quota",
            "rate limit",
            "ratelimit",
            "too many requests",
        )
    )


def is_quota_exhausted(exc: BaseException) -> bool:
    """Return True when a 429/RESOURCE_EXHAUSTED error carries retry-after > 60s."""
    if not is_rate_limit_error(exc):
        return False
    retry_after = extract_retry_after_seconds(exc)
    return retry_after is not None and retry_after > 60.0


def is_retryable_provider_error(exc: BaseException) -> bool:
    """Return True for transient 429, 5xx, connection, or timeout provider errors."""
    if is_quota_exhausted(exc):
        return False
    if isinstance(exc, TimeoutError):
        return True
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int) and (status_code == 429 or 500 <= status_code < 600):
        return True
    msg = f"{type(exc).__name__}: {exc}".lower()
    markers = (
        "429",
        "rate limit",
        "ratelimit",
        "too many requests",
        "500",
        "502",
        "503",
        "504",
        "deadline_exceeded",
        "gateway timeout",
        "timed out",
        "timeout",
        "service unavailable",
        "internal server error",
        "overloaded",
    )
    return any(marker in msg for marker in markers)


def is_provider_error(exc: BaseException) -> bool:
    """Return True when `exc` originated from a provider/transport failure."""
    if is_quota_exhausted(exc) or is_retryable_provider_error(exc):
        return True
    exc_module = type(exc).__module__.lower()
    return any(
        pkg in exc_module
        for pkg in (
            "langchain_google_genai",
            "google.genai",
            "anthropic",
            "openai",
            "httpx",
        )
    )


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
    """Create a temperature-0 LangChain chat model with explicit timeout and no hidden retries."""
    cfg = config or BenchmarkConfig.from_env()

    provider_norm, model_id = parse_model_spec(model_name)
    temperature = cfg.temperature if include_temperature else None
    request_timeout = cfg.timeout_for_model(model_name)
    extra_body = cfg.extra_params_for_model(model_name) or None

    if provider_norm == "anthropic":
        if not cfg.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set in environment or .env")
        return ChatAnthropic(
            model_name=model_id,
            temperature=temperature,
            default_request_timeout=request_timeout,
            max_retries=0,
            api_key=SecretStr(cfg.anthropic_api_key),
        )

    if provider_norm == "openai":
        if not cfg.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set in environment or .env")
        return ChatOpenAI(
            model=model_id,
            temperature=temperature,
            request_timeout=request_timeout,
            max_retries=0,
            api_key=SecretStr(cfg.openai_api_key),
            extra_body=extra_body,
        )

    if provider_norm == "google":
        if not cfg.google_api_key:
            raise ValueError("GOOGLE_API_KEY is not set in environment or .env")
        return ChatGoogleGenerativeAI(
            model=model_id,
            temperature=temperature,
            timeout=request_timeout,
            max_retries=1,
            google_api_key=cfg.google_api_key,
        )

    if provider_norm == "openrouter":
        if not cfg.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is not set in environment or .env")
        return ChatOpenAI(
            model=model_id,
            temperature=temperature,
            request_timeout=request_timeout,
            max_retries=0,
            api_key=SecretStr(cfg.openrouter_api_key),
            base_url=cfg.openrouter_base_url,
            extra_body=extra_body,
        )

    if provider_norm == "nvidia":
        if not cfg.nvidia_api_key:
            raise ValueError("NVIDIA_API_KEY is not set in environment or .env")
        return ChatOpenAI(
            model=model_id,
            temperature=temperature,
            request_timeout=request_timeout,
            max_retries=0,
            api_key=SecretStr(cfg.nvidia_api_key),
            base_url=cfg.nvidia_base_url,
            extra_body=extra_body,
        )

    raise ValueError(f"Unsupported model provider '{provider_norm}' for model '{model_name}'")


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
        "Prefix with 'anthropic/', 'openai/', 'google/', 'openrouter/', or 'nvidia:'."
    )
