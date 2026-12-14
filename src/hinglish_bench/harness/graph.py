"""Explicit LangGraph StateGraph harness shared identically across all models."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import Annotated, Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from hinglish_bench.harness.control import RunControl
from hinglish_bench.harness.models import (
    extract_retry_after_seconds,
    is_provider_error,
    is_quota_exhausted,
    is_rate_limit_error,
    is_retryable_provider_error,
    is_temperature_rejection,
    strip_temperature,
)
from hinglish_bench.harness.trajectory import ModelCallTiming, RunStatus
from hinglish_bench.services.base import DEFAULT_FROZEN_TIME_ISO, FrozenClock

SYSTEM_PROMPT_TEMPLATE = (
    "You are an assistant helping a user complete tasks using the provided mock UPI "
    "and railway tools.\n"
    "Today's date is {today_date} ({weekday}, IST). Tomorrow is {tomorrow_date}.\n"
    "Use only the available tools and verified tool outputs. "
    "Do not invent IDs, balances, fares, or booking confirmations. "
    "Pass ISO-8601 dates (YYYY-MM-DD) to railway tools and integer rupees to UPI transfer "
    "and request tools. "
    "Avoid repeating state-changing actions unless retrying with the same idempotency_key. "
    "If a request is ambiguous, or an action fails or cannot be completed as asked, "
    "tell the user and ask how to proceed instead of guessing or substituting a different action."
)


def build_system_prompt(clock: FrozenClock) -> str:
    """Render the shared system prompt with frozen today/tomorrow ISO dates, weekday, and IST."""
    now = clock.now()
    today = now.date()
    tomorrow = today + timedelta(days=1)
    return SYSTEM_PROMPT_TEMPLATE.format(
        today_date=today.isoformat(),
        tomorrow_date=tomorrow.isoformat(),
        weekday=now.strftime("%A"),
    )


class AgentState(BaseModel):
    """Graph state tracking messages, step count, timing/retries, and termination."""

    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    step_count: int = 0
    max_steps: int = 15
    temperature_applied: bool = True
    status: RunStatus = "ok"
    error_type: str | None = None
    error_message: str | None = None
    model_calls: list[ModelCallTiming] = Field(default_factory=list)
    model_seconds: float = 0.0
    retry_count: int = 0
    wait_seconds: float = 0.0
    retry_wait_seconds: float = 0.0
    pacing_wait_seconds: float = 0.0
    paused_seconds: float = 0.0
    terminated_reason: str | None = None


class RequestPacer:
    """Spaces outbound model invocations to stay under `max_requests_per_minute` (RPM)."""

    def __init__(
        self,
        max_requests_per_minute: float = 30.0,
        *,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.max_requests_per_minute = max_requests_per_minute
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._last_request_at: float | None = None
        self.request_count = 0
        self.total_slept_seconds = 0.0
        self.last_paused_seconds = 0.0

    @property
    def min_interval_seconds(self) -> float:
        """Return minimum delay in seconds between requests (0 when pacing is disabled)."""
        if self.max_requests_per_minute <= 0:
            return 0.0
        return 60.0 / self.max_requests_per_minute

    def acquire(self, control: RunControl | None = None) -> float:
        """Wait as needed before issuing a model call; returns seconds slept."""
        clock = self._clock_fn or time.monotonic
        sleep = self._sleep_fn or time.sleep
        slept = 0.0
        paused = 0.0
        interval = self.min_interval_seconds
        if interval > 0 and self._last_request_at is not None:
            now = clock()
            remaining = interval - (now - self._last_request_at)
            if remaining > 0:
                if control is None:
                    sleep(remaining)
                    slept = remaining
                else:
                    started = clock()
                    _, paused = control.wait_timed(remaining)
                    slept = max(0.0, (clock() - started) - paused)
                self.total_slept_seconds += slept
        self.last_paused_seconds = paused
        self._last_request_at = clock()
        self.request_count += 1
        return slept


def build_agent_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    clock: FrozenClock | None = None,
    max_steps: int = 15,
    max_retries: int = 2,
    retry_base_wait_seconds: float = 1.0,
    rate_limit_max_retries: int = 5,
    rate_limit_base_wait_seconds: float = 5.0,
    rate_limit_max_wait_seconds: float = 60.0,
    max_requests_per_minute: float = 30.0,
    pacer: RequestPacer | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    control: RunControl | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> CompiledStateGraph[AgentState, Any, AgentState, AgentState]:
    """Build an explicit agent-tool loop graph with step limits, pacing, and explicit retries."""
    tool_list = list(tools)
    tool_map = {tool.name: tool for tool in tool_list}
    active_bound = model.bind_tools(tool_list) if tool_list else model
    system_prompt = build_system_prompt(clock or FrozenClock(DEFAULT_FROZEN_TIME_ISO))
    active_pacer = (
        pacer
        if pacer is not None
        else RequestPacer(max_requests_per_minute=max_requests_per_minute)
    )

    def agent_node(state: AgentState) -> dict[str, Any]:
        nonlocal active_bound
        effective_max_steps = state.max_steps if state.max_steps > 0 else max_steps
        if state.step_count >= effective_max_steps:
            return {"terminated_reason": "max_steps_reached"}

        has_system = bool(state.messages) and isinstance(state.messages[0], SystemMessage)
        call_messages = (
            state.messages
            if has_system
            else [SystemMessage(content=system_prompt), *state.messages]
        )

        temperature_applied = state.temperature_applied
        next_step = state.step_count + 1
        call_retries = 0
        call_wait = 0.0
        call_pacing_wait = 0.0
        call_paused = 0.0
        transient_attempt = 0
        rate_limit_attempt = 0
        pure_model_seconds = 0.0
        response: BaseMessage | None = None
        last_error: BaseException | None = None

        def cancelled_result() -> dict[str, Any]:
            timing = ModelCallTiming(
                step=next_step,
                model_seconds=round(pure_model_seconds, 4),
                retries=call_retries,
                wait_seconds=round(call_wait, 4),
                retry_wait_seconds=round(call_wait, 4),
                pacing_wait_seconds=round(call_pacing_wait, 4),
                paused_seconds=round(call_paused, 4),
            )
            return {
                "status": "aborted",
                "error_type": "cancelled",
                "error_message": "Run cancelled by user.",
                "terminated_reason": "cancelled",
                "temperature_applied": temperature_applied,
                "model_calls": [*state.model_calls, timing],
                "model_seconds": round(state.model_seconds + pure_model_seconds, 4),
                "retry_count": state.retry_count + call_retries,
                "wait_seconds": round(state.wait_seconds + call_wait, 4),
                "retry_wait_seconds": round(state.retry_wait_seconds + call_wait, 4),
                "pacing_wait_seconds": round(state.pacing_wait_seconds + call_pacing_wait, 4),
                "paused_seconds": round(state.paused_seconds + call_paused, 4),
                "step_count": next_step,
            }

        while True:
            if control is not None:
                ok, paused_dt = control.checkpoint_timed()
                call_paused += paused_dt
                if not ok:
                    return cancelled_result()
            if progress_callback is not None:
                progress_callback(
                    {"event": "model_attempt", "step": next_step, "attempt": call_retries + 1}
                )
            pacing_wait = active_pacer.acquire(control=control)
            call_pacing_wait += pacing_wait
            call_paused += active_pacer.last_paused_seconds
            if progress_callback is not None and pacing_wait > 0:
                progress_callback(
                    {
                        "event": "pacing_wait",
                        "step": next_step,
                        "wait_seconds": round(pacing_wait, 4),
                    }
                )
            if control is not None:
                ok, paused_dt = control.checkpoint_timed()
                call_paused += paused_dt
                if not ok:
                    return cancelled_result()
            t0 = time.perf_counter()
            try:
                response = active_bound.invoke(call_messages)
                pure_model_seconds += time.perf_counter() - t0
                break
            except Exception as exc:
                pure_model_seconds += time.perf_counter() - t0
                if temperature_applied and is_temperature_rejection(exc):
                    no_temp_model = strip_temperature(model)
                    active_bound = (
                        no_temp_model.bind_tools(tool_list) if tool_list else no_temp_model
                    )
                    temperature_applied = False
                    call_retries += 1
                    if progress_callback is not None:
                        progress_callback(
                            {"event": "model_retry", "step": next_step, "reason": "temperature"}
                        )
                    continue

                if is_quota_exhausted(exc):
                    last_error = exc
                    break

                if is_rate_limit_error(exc):
                    if rate_limit_attempt < rate_limit_max_retries:
                        retry_after = extract_retry_after_seconds(exc)
                        if retry_after is not None and retry_after <= 60.0:
                            backoff = min(max(0.0, retry_after), rate_limit_max_wait_seconds)
                        else:
                            backoff = min(
                                rate_limit_base_wait_seconds * (2**rate_limit_attempt),
                                rate_limit_max_wait_seconds,
                            )
                        rate_limit_attempt += 1
                        call_retries += 1
                        if backoff > 0:
                            if control is None:
                                sleep_fn(backoff)
                                call_wait += backoff
                            else:
                                started = time.perf_counter()
                                ok, paused_dt = control.wait_timed(backoff)
                                call_paused += paused_dt
                                call_wait += max(0.0, (time.perf_counter() - started) - paused_dt)
                                if not ok:
                                    return cancelled_result()
                        if progress_callback is not None:
                            progress_callback(
                                {
                                    "event": "model_retry",
                                    "step": next_step,
                                    "reason": "rate_limit",
                                    "wait_seconds": backoff,
                                }
                            )
                        continue
                    last_error = exc
                    break

                if is_retryable_provider_error(exc) and transient_attempt < max_retries:
                    backoff = retry_base_wait_seconds * (2**transient_attempt)
                    transient_attempt += 1
                    call_retries += 1
                    if backoff > 0:
                        if control is None:
                            sleep_fn(backoff)
                            call_wait += backoff
                        else:
                            started = time.perf_counter()
                            ok, paused_dt = control.wait_timed(backoff)
                            call_paused += paused_dt
                            call_wait += max(0.0, (time.perf_counter() - started) - paused_dt)
                            if not ok:
                                return cancelled_result()
                    if progress_callback is not None:
                        progress_callback(
                            {
                                "event": "model_retry",
                                "step": next_step,
                                "reason": "transient_provider_error",
                                "wait_seconds": backoff,
                            }
                        )
                    continue

                if is_provider_error(exc):
                    last_error = exc
                    break
                raise

        timing = ModelCallTiming(
            step=next_step,
            model_seconds=round(pure_model_seconds, 4),
            retries=call_retries,
            wait_seconds=round(call_wait, 4),
            retry_wait_seconds=round(call_wait, 4),
            pacing_wait_seconds=round(call_pacing_wait, 4),
            paused_seconds=round(call_paused, 4),
        )
        updated_calls = [*state.model_calls, timing]
        total_model_sec = round(state.model_seconds + pure_model_seconds, 4)
        total_retries = state.retry_count + call_retries
        total_retry_wait = round(state.retry_wait_seconds + call_wait, 4)
        total_pacing_wait = round(state.pacing_wait_seconds + call_pacing_wait, 4)
        total_wait = total_retry_wait
        total_paused = round(state.paused_seconds + call_paused, 4)

        if last_error is not None or response is None:
            err_text = (
                f"{type(last_error).__name__}: {last_error}"
                if last_error is not None
                else "Unknown provider error"
            )
            if last_error is not None and is_quota_exhausted(last_error):
                err_type = "quota_exhausted"
            elif last_error is not None and is_rate_limit_error(last_error):
                err_type = "rate_limited"
            else:
                err_type = "provider_error"
            err_status: RunStatus = (
                "aborted" if err_type in ("quota_exhausted", "rate_limited") else "error"
            )
            error_payload: dict[str, Any] = {
                "step_count": next_step,
                "temperature_applied": temperature_applied,
                "status": err_status,
                "error_type": err_type,
                "error_message": err_text,
                "model_calls": updated_calls,
                "model_seconds": total_model_sec,
                "retry_count": total_retries,
                "wait_seconds": total_wait,
                "retry_wait_seconds": total_retry_wait,
                "pacing_wait_seconds": total_pacing_wait,
                "paused_seconds": total_paused,
                "terminated_reason": err_type,
            }
            if not has_system:
                error_payload["messages"] = [SystemMessage(content=system_prompt)]
            return error_payload

        if progress_callback is not None:
            progress_callback(
                {
                    "event": "model_response",
                    "step": next_step,
                    "tool_names": [tc["name"] for tc in response.tool_calls]
                    if isinstance(response, AIMessage)
                    else [],
                    "text": response.content if isinstance(response.content, str) else "",
                }
            )

        has_tool_calls = isinstance(response, AIMessage) and bool(response.tool_calls)
        reason = None if has_tool_calls else "completed"
        if has_tool_calls and next_step >= effective_max_steps:
            reason = "max_steps_reached"

        out_messages: list[BaseMessage] = (
            [response] if has_system else [SystemMessage(content=system_prompt), response]
        )
        return {
            "messages": out_messages,
            "step_count": next_step,
            "temperature_applied": temperature_applied,
            "status": "ok",
            "model_calls": updated_calls,
            "model_seconds": total_model_sec,
            "retry_count": total_retries,
            "wait_seconds": total_wait,
            "retry_wait_seconds": total_retry_wait,
            "pacing_wait_seconds": total_pacing_wait,
            "paused_seconds": total_paused,
            "terminated_reason": reason,
        }

    def tool_node(state: AgentState) -> dict[str, Any]:
        last_message = state.messages[-1]
        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return {}

        tool_messages: list[ToolMessage] = []
        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_call_id = str(tool_call.get("id") or tool_name)
            tool = tool_map.get(tool_name)
            if tool is None:
                tool_messages.append(
                    ToolMessage(
                        content=f"Unknown tool: {tool_name}",
                        name=tool_name,
                        tool_call_id=tool_call_id,
                    )
                )
                continue

            if control is not None and not control.checkpoint():
                tool_messages.append(
                    ToolMessage(
                        content="Run cancelled before this tool could execute.",
                        name=tool_name,
                        tool_call_id=tool_call_id,
                    )
                )
                break

            if progress_callback is not None:
                progress_callback({"event": "tool_started", "tool_name": tool_name})

            try:
                result = tool.invoke(tool_call["args"])
                content = result.model_dump_json() if isinstance(result, BaseModel) else str(result)
            except Exception as exc:  # noqa: BLE001
                content = f"Tool error ({type(exc).__name__}): {exc}"

            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "tool_completed",
                        "tool_name": tool_name,
                        "result": content[:600],
                    }
                )

            tool_messages.append(
                ToolMessage(
                    content=content,
                    name=tool_name,
                    tool_call_id=tool_call_id,
                )
            )
        return {"messages": tool_messages}

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        effective_max_steps = state.max_steps if state.max_steps > 0 else max_steps
        if state.status in ("error", "aborted") or state.terminated_reason is not None:
            return "__end__"
        if state.step_count >= effective_max_steps:
            return "__end__"
        last_message = state.messages[-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return "__end__"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()
