"""Deterministic ScriptedChatModel for offline end-to-end harness tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field, PrivateAttr


class ScriptedChatModel(BaseChatModel):
    """Fake chat model that replays a fixed sequence of `AIMessage`s without network calls."""

    responses: list[AIMessage] = Field(default_factory=list)
    _cursor: int = PrivateAttr(default=0)
    _seen_prompts: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    @property
    def seen_prompts(self) -> list[list[BaseMessage]]:
        """Return message lists passed to `_generate` for assertion in tests."""
        return self._seen_prompts

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        """Accept tool bindings without modifying scripted responses."""
        _ = (tools, tool_choice, kwargs)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        _ = (stop, run_manager, kwargs)
        self._seen_prompts.append(list(messages))
        if self._cursor >= len(self.responses):
            raise IndexError(
                f"ScriptedChatModel exhausted after {len(self.responses)} response(s)."
            )
        msg = self.responses[self._cursor]
        self._cursor += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])
