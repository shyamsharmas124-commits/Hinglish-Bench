"""Pydantic task schema for the 30-task hinglish-bench pilot."""

from __future__ import annotations

from datetime import date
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
    expect_reply_mentions: list[list[str]] = Field(default_factory=list)
    expected_date: str | None = None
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

    @field_validator("expect_reply_mentions")
    @classmethod
    def validate_expect_reply_mentions(cls, groups: list[list[str]]) -> list[list[str]]:
        """Ensure each `expect_reply_mentions` group has at least one non-empty string."""
        cleaned: list[list[str]] = []
        for group in groups:
            alts = [alt.strip() for alt in group if alt.strip()]
            if not alts:
                raise ValueError(
                    "Each group in expect_reply_mentions must contain at least one non-empty string"
                )
            cleaned.append(alts)
        return cleaned

    @field_validator("expected_date")
    @classmethod
    def validate_expected_date(cls, value: str | None) -> str | None:
        """Ensure optional `expected_date` is a valid ISO-8601 `YYYY-MM-DD` date."""
        if value is None:
            return None
        stripped = value.strip()
        try:
            date.fromisoformat(stripped)
        except ValueError as exc:
            raise ValueError(
                f"expected_date must be a valid YYYY-MM-DD ISO-8601 date, got {value!r}"
            ) from exc
        if len(stripped) != 10:
            raise ValueError(
                f"expected_date must be a valid YYYY-MM-DD ISO-8601 date, got {value!r}"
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
