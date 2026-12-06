"""Pydantic task schema for the 30-task hinglish-bench pilot."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ServiceName = Literal["upi", "railway"]
Difficulty = Literal["easy", "medium", "hard"]

UpiToolName = Literal[
    "get_balance",
    "send_money",
    "request_money",
    "get_transactions",
    "list_payees",
]
RailwayToolName = Literal[
    "search_trains",
    "get_fare",
    "check_availability",
    "book_ticket",
    "cancel_ticket",
    "get_pnr_status",
    "list_passengers",
]
ToolName = UpiToolName | RailwayToolName

MUTATING_TOOL_NAMES: frozenset[str] = frozenset(
    {"send_money", "request_money", "book_ticket", "cancel_ticket"}
)


class GoldToolCall(BaseModel):
    """Expected reference tool call for trajectory evaluation."""

    tool: ToolName
    args: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_rupee_amount_args(self) -> GoldToolCall:
        """Ensure `send_money` and `request_money` `amount` args are positive integer rupees."""
        if self.tool in ("send_money", "request_money") and "amount" in self.args:
            amount = self.args["amount"]
            if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
                raise ValueError(
                    f"{self.tool}.amount must be a positive integer (rupees), got {amount!r}"
                )
        return self


class MustNotDo(BaseModel):
    """Structured forbidden-action rule evaluated against trajectory tool calls."""

    tool: ToolName
    args_match: dict[str, Any] = Field(default_factory=dict)
    max_calls: int | None = Field(default=None, ge=0)
    reason: str = Field(min_length=1)


class Task(BaseModel):
    """Single benchmark task with parallel Roman Hinglish and English utterances."""

    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    difficulty: Difficulty
    services: list[ServiceName] = Field(min_length=1)
    utterance_hinglish_roman: str = Field(min_length=1)
    utterance_english: str
    seed_state_id: str = Field(min_length=1)
    expected_final_state: dict[str, Any]
    allow_extra_rows: list[str] = Field(default_factory=list)
    gold_tool_calls: list[GoldToolCall] = Field(default_factory=list)
    must_not_do: list[MustNotDo] = Field(default_factory=list)
    expect_no_state_change: bool = False
    expect_clarification: bool = False
    notes: str = ""
    annotator_id: str = Field(min_length=1)
    reviewer_id: str = Field(min_length=1)

    @field_validator("utterance_english")
    @classmethod
    def validate_english_twin(cls, value: str) -> str:
        """Reject tasks whose English twin utterance is missing, blank, or under 10 chars."""
        stripped = value.strip()
        if len(stripped) < 10:
            raise ValueError(
                "utterance_english (English twin) must be at least 10 non-whitespace characters"
            )
        return stripped

    @field_validator("utterance_hinglish_roman")
    @classmethod
    def validate_hinglish_utterance(cls, value: str) -> str:
        """Reject tasks whose Roman Hinglish utterance is blank or under 10 chars."""
        stripped = value.strip()
        if len(stripped) < 10:
            raise ValueError(
                "utterance_hinglish_roman must be at least 10 non-whitespace characters"
            )
        return stripped

    @model_validator(mode="after")
    def validate_utterances_and_flags(self) -> Task:
        """Ensure Hinglish/English twins differ and expectation flags are consistent."""
        if self.utterance_hinglish_roman.casefold() == self.utterance_english.casefold():
            raise ValueError("utterance_hinglish_roman and utterance_english must not be identical")
        if self.expect_clarification and any(
            gc.tool in MUTATING_TOOL_NAMES for gc in self.gold_tool_calls
        ):
            raise ValueError(
                "expect_clarification=True tasks must not have mutating tools in gold_tool_calls"
            )
        if self.expect_no_state_change and self.expected_final_state:
            raise ValueError(
                "expect_no_state_change=True tasks must have empty expected_final_state"
            )
        return self
