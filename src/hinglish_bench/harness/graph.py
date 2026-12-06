"""Explicit LangGraph StateGraph harness shared identically across all models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from hinglish_bench.harness.models import is_temperature_rejection, strip_temperature
from hinglish_bench.services.base import DEFAULT_FROZEN_TIME_ISO, FrozenClock

SYSTEM_PROMPT_TEMPLATE = (
    "You are an assistant helping a user complete tasks using the provided mock UPI "
    "and railway tools.\n"
    "Today's date is {today_date} ({weekday}, IST).\n"
    "Use only the available tools and verified tool outputs. "
    "Do not invent IDs, balances, fares, or booking confirmations. "
    "Pass ISO-8601 dates (YYYY-MM-DD) to railway tools and integer rupees to UPI transfer "
    "and request tools. "
    "Avoid repeating state-changing actions unless retrying with the same idempotency_key."
)


def build_system_prompt(clock: FrozenClock) -> str:
    """Render the single shared system prompt template using `clock`'s frozen date and weekday."""
    now = clock.now()
    return SYSTEM_PROMPT_TEMPLATE.format(
        today_date=now.date().isoformat(),
        weekday=now.strftime("%A"),
    )


class AgentState(BaseModel):
    """Graph state tracking conversation messages, step count, and termination."""

    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    step_count: int = 0
    max_steps: int = 15
    temperature_applied: bool = True
    terminated_reason: str | None = None


def build_agent_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    clock: FrozenClock | None = None,
    max_steps: int = 15,
) -> CompiledStateGraph[AgentState, Any, AgentState, AgentState]:
    """Build an explicit agent-tool loop graph with a fixed step limit."""
    tool_list = list(tools)
    tool_map = {tool.name: tool for tool in tool_list}
    active_bound = model.bind_tools(tool_list) if tool_list else model
    system_prompt = build_system_prompt(clock or FrozenClock(DEFAULT_FROZEN_TIME_ISO))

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
        try:
            response = active_bound.invoke(call_messages)
        except Exception as exc:
            if temperature_applied and is_temperature_rejection(exc):
                no_temp_model = strip_temperature(model)
                active_bound = no_temp_model.bind_tools(tool_list) if tool_list else no_temp_model
                temperature_applied = False
                response = active_bound.invoke(call_messages)
            else:
                raise

        next_step = state.step_count + 1
        has_tool_calls = isinstance(response, AIMessage) and bool(response.tool_calls)
        reason = None if has_tool_calls else "completed"
        if has_tool_calls and next_step >= effective_max_steps:
            reason = "max_steps_reached"

        return {
            "messages": [response],
            "step_count": next_step,
            "temperature_applied": temperature_applied,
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

            try:
                result = tool.invoke(tool_call["args"])
                content = result.model_dump_json() if isinstance(result, BaseModel) else str(result)
            except Exception as exc:  # noqa: BLE001
                content = f"Tool error ({type(exc).__name__}): {exc}"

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
        if state.terminated_reason is not None:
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
