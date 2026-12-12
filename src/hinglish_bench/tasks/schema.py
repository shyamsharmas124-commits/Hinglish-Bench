"""Pydantic task schema for the hinglish-bench pilot."""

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
MUTATING_TABLE_NAMES: frozenset[str] = frozenset(
    {"upi_transactions", "upi_collect_requests", "railway_bookings"}
)
SERVICE_TOOLS: dict[ServiceName, frozenset[str]] = {
    "upi": frozenset(
        {"get_balance", "send_money", "request_money", "get_transactions", "list_payees"}
    ),
    "railway": frozenset(
        {
            "search_trains",
            "get_fare",
            "check_availability",
            "book_ticket",
            "cancel_ticket",
            "get_pnr_status",
            "list_passengers",
        }
    ),
}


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


class PairedUtterance(BaseModel):
    """A scripted follow-up turn with aligned Hinglish and English wording."""

    utterance_hinglish_roman: str = Field(min_length=10)
    utterance_english: str = Field(min_length=10)

    @model_validator(mode="after")
    def validate_pair(self) -> PairedUtterance:
        self.utterance_hinglish_roman = self.utterance_hinglish_roman.strip()
        self.utterance_english = self.utterance_english.strip()
        if len(self.utterance_hinglish_roman) < 10 or len(self.utterance_english) < 10:
            raise ValueError(
                "follow-up utterances must each contain at least 10 non-whitespace characters"
            )
        if self.utterance_hinglish_roman.casefold() == self.utterance_english.casefold():
            raise ValueError("follow-up Hinglish and English utterances must not be identical")
        return self


class Task(BaseModel):
    """Single benchmark task with parallel Roman Hinglish and English utterances."""

    id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
        description=(
            "Unique filename-safe identifier using letters, numbers, dots, "
            "underscores, and hyphens."
        ),
    )
    category: str = Field(min_length=1)
    difficulty: Difficulty
    services: list[ServiceName] = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    utterance_hinglish_roman: str = Field(min_length=1)
    utterance_english: str
    follow_up_turns: list[PairedUtterance] = Field(default_factory=list)
    seed_state_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
    )
    seed_state_ids: dict[ServiceName, str] = Field(
        default_factory=dict,
        description="Optional per-service seed overrides for composable multi-service tasks.",
    )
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

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, values: list[str]) -> list[str]:
        """Normalize tags while requiring unique, non-empty labels."""
        normalized = [value.strip().casefold().replace(" ", "_") for value in values]
        if any(not value for value in normalized):
            raise ValueError("tags must not contain empty values")
        if len(set(normalized)) != len(normalized):
            raise ValueError("tags must be unique")
        return normalized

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
        if len(set(self.services)) != len(self.services):
            raise ValueError("services must not contain duplicates")
        if set(self.seed_state_ids) - set(self.services):
            raise ValueError("seed_state_ids may only name services listed in services")
        for service_name, seed_id in self.seed_state_ids.items():
            if (
                not seed_id
                or len(seed_id) > 100
                or not seed_id[0].isalnum()
                or any(not (char.isalnum() or char in "._-") for char in seed_id)
            ):
                raise ValueError(f"seed_state_ids.{service_name} must be a safe seed identifier")
        if self.utterance_hinglish_roman.casefold() == self.utterance_english.casefold():
            raise ValueError("utterance_hinglish_roman and utterance_english must not be identical")
        for call in self.gold_tool_calls:
            service_for_tool = "upi" if call.tool in SERVICE_TOOLS["upi"] else "railway"
            if service_for_tool not in self.services:
                raise ValueError(
                    f"gold tool '{call.tool}' requires service '{service_for_tool}' in services"
                )
        if set(self.expected_final_state) - set(self.services):
            raise ValueError("expected_final_state may only contain services listed in services")
        allowed_extra_tables = MUTATING_TABLE_NAMES
        unknown_extra_tables = set(self.allow_extra_rows) - allowed_extra_tables
        if unknown_extra_tables:
            raise ValueError(
                "allow_extra_rows contains unsupported table(s): "
                + ", ".join(sorted(unknown_extra_tables))
            )
        tables_with_assertions = any(
            isinstance(service_state, dict)
            and isinstance(service_state.get("tables"), dict)
            and any(
                bool(rows) or (table_name in MUTATING_TABLE_NAMES and isinstance(rows, list))
                for table_name, rows in service_state["tables"].items()
            )
            for service_state in self.expected_final_state.values()
        )
        has_oracle = (
            tables_with_assertions
            or self.expect_no_state_change
            or self.expect_clarification
            or bool(self.expect_reply_mentions)
        )
        if not has_oracle:
            raise ValueError(
                "task needs a scoring oracle: expected state, expect_no_state_change, "
                "expect_clarification, or expect_reply_mentions"
            )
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

    def seed_id_for_service(self, service_name: ServiceName) -> str:
        """Return the per-service seed override or the shared legacy seed ID."""
        return self.seed_state_ids.get(service_name, self.seed_state_id)
