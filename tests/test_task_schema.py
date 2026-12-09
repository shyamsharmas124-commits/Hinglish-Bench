"""Tests for the Pydantic Task schema and JSONL loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from hinglish_bench.tasks.loader import load_tasks
from hinglish_bench.tasks.schema import MustNotDo, Task


def _valid_task_payload() -> dict[str, Any]:
    return {
        "id": "pilot-001",
        "category": "upi_transfer",
        "difficulty": "easy",
        "services": ["upi"],
        "utterance_hinglish_roman": "Bhai chai wale ko 25 rupaye bhej de.",
        "utterance_english": "Send 25 rupees to the tea seller.",
        "seed_state_id": "upi_default",
        "expected_final_state": {"upi": {"accounts": []}},
        "gold_tool_calls": [
            {
                "tool": "send_money",
                "args": {"payee_vpa": "chai.corner@mockupi", "amount": 25, "note": "chai"},
            },
        ],
        "must_not_do": [
            {
                "tool": "send_money",
                "args_match": {},
                "max_calls": 1,
                "reason": "never pay twice",
            }
        ],
        "annotator_id": "ann-01",
        "reviewer_id": "rev-01",
    }


def test_task_schema_accepts_valid_task() -> None:
    """A complete task with an English twin and integer rupee tool arg validates cleanly."""
    task = Task.model_validate(_valid_task_payload())
    assert task.id == "pilot-001"
    assert task.utterance_english == "Send 25 rupees to the tea seller."
    assert task.gold_tool_calls[0].tool == "send_money"
    assert task.gold_tool_calls[0].args["amount"] == 25
    assert task.allow_extra_rows == []
    assert task.notes == ""
    assert task.expect_no_state_change is False
    assert task.expect_clarification is False
    assert isinstance(task.must_not_do[0], MustNotDo)
    assert task.must_not_do[0].max_calls == 1


def test_task_schema_rejects_short_or_identical_utterances() -> None:
    """Utterances under 10 characters or identical Hinglish/English twins must be rejected."""
    short_hinglish = _valid_task_payload()
    short_hinglish["utterance_hinglish_roman"] = "Bhej do."
    with pytest.raises(ValidationError, match="10"):
        Task.model_validate(short_hinglish)

    short_english = _valid_task_payload()
    short_english["utterance_english"] = "Send now."
    with pytest.raises(ValidationError, match="10"):
        Task.model_validate(short_english)

    identical = _valid_task_payload()
    identical["utterance_hinglish_roman"] = "Send 25 rupees to the tea seller."
    identical["utterance_english"] = "Send 25 rupees to the tea seller."
    with pytest.raises(ValidationError, match="identical"):
        Task.model_validate(identical)


def test_task_schema_rejects_inconsistent_clarification_or_no_state_change_flags() -> None:
    """Clarification tasks reject mutating gold calls; no-state-change rejects expected state."""
    bad_clarify = _valid_task_payload()
    bad_clarify["expect_clarification"] = True
    bad_clarify["expected_final_state"] = {}
    with pytest.raises(ValidationError, match="mutating"):
        Task.model_validate(bad_clarify)

    bad_no_change = _valid_task_payload()
    bad_no_change["expect_no_state_change"] = True
    with pytest.raises(ValidationError, match="empty expected_final_state"):
        Task.model_validate(bad_no_change)


def test_task_schema_accepts_optional_flags_allow_extra_rows_and_notes() -> None:
    """Optional `allow_extra_rows`, `notes`, and bool expectation flags validate cleanly."""
    payload = _valid_task_payload()
    payload["expect_no_state_change"] = True
    payload["expect_clarification"] = True
    payload["expected_final_state"] = {}
    payload["gold_tool_calls"] = [{"tool": "list_payees", "args": {}}]
    payload["allow_extra_rows"] = ["upi_transactions"]
    payload["notes"] = "Free-text reviewer note; never scored."
    task = Task.model_validate(payload)
    assert task.expect_no_state_change is True
    assert task.expect_clarification is True
    assert task.allow_extra_rows == ["upi_transactions"]
    assert task.notes == "Free-text reviewer note; never scored."


def test_task_schema_rejects_missing_english_twin() -> None:
    """Tasks missing `utterance_english` or with a blank twin must be rejected."""
    missing_payload = _valid_task_payload()
    del missing_payload["utterance_english"]
    with pytest.raises(ValidationError):
        Task.model_validate(missing_payload)

    blank_payload = _valid_task_payload()
    blank_payload["utterance_english"] = "   "
    with pytest.raises(ValidationError, match="utterance_english"):
        Task.model_validate(blank_payload)


def test_task_schema_rejects_unknown_gold_tool_name() -> None:
    """Tasks referencing non-canonical tool names in gold_tool_calls must be rejected."""
    bad_payload = _valid_task_payload()
    bad_payload["gold_tool_calls"] = [{"tool": "upi_send_money", "args": {}}]
    with pytest.raises(ValidationError):
        Task.model_validate(bad_payload)


def test_task_schema_rejects_invalid_must_not_do() -> None:
    """Structured MustNotDo rejects free-form strings, unknown tools, and empty reasons."""
    str_payload = _valid_task_payload()
    str_payload["must_not_do"] = ["never pay twice"]
    with pytest.raises(ValidationError):
        Task.model_validate(str_payload)

    bad_tool_payload = _valid_task_payload()
    bad_tool_payload["must_not_do"] = [{"tool": "bad_tool", "reason": "nope"}]
    with pytest.raises(ValidationError):
        Task.model_validate(bad_tool_payload)


def test_task_schema_rejects_non_integer_upi_rupee_amount() -> None:
    """Gold tool calls for `send_money`/`request_money` must use positive integer rupees."""
    float_payload = _valid_task_payload()
    float_payload["gold_tool_calls"] = [
        {"tool": "send_money", "args": {"payee_vpa": "chai.corner@mockupi", "amount": 25.5}},
    ]
    with pytest.raises(ValidationError, match="rupees"):
        Task.model_validate(float_payload)


def test_pilot_tasks_file_validates_cleanly() -> None:
    """The pilot tasks JSONL file loads and validates cleanly against the Task schema."""
    tasks = load_tasks(Path("data/pilot/tasks.jsonl"))
    assert len(tasks) >= 1
    assert all(task.utterance_english.strip() for task in tasks)


def test_task_schema_validates_expect_reply_mentions() -> None:
    """`expect_reply_mentions` accepts non-empty groups and rejects empty groups."""
    payload = _valid_task_payload()
    payload["expect_reply_mentions"] = [["sold out", "seat nahi"]]
    task = Task.model_validate(payload)
    assert task.expect_reply_mentions == [["sold out", "seat nahi"]]

    bad_payload = _valid_task_payload()
    bad_payload["expect_reply_mentions"] = [["   "]]
    with pytest.raises(ValidationError, match="expect_reply_mentions"):
        Task.model_validate(bad_payload)


def test_task_schema_expected_date_and_pilot_assignments() -> None:
    """`expected_date` validates ISO-8601 dates and is set on every railway pilot task."""
    payload = _valid_task_payload()
    payload["expected_date"] = "2026-11-02"
    assert Task.model_validate(payload).expected_date == "2026-11-02"

    bad_payload = _valid_task_payload()
    bad_payload["expected_date"] = "tomorrow"
    with pytest.raises(ValidationError, match="expected_date"):
        Task.model_validate(bad_payload)

    pilot_tasks = {t.id: t for t in load_tasks(Path("data/pilot/tasks.jsonl"))}
    expected_dates = {
        "hb-cond-001": "2026-11-02",
        "hb-fail-001": "2026-11-02",
        "hb-temp-001": "2026-11-01",
        "hb-temp-002": "2026-11-02",
        "hb-temp-003": "2026-11-03",
        "hb-temp-004": "2026-11-03",
        "hb-temp-005": "2026-11-04",
    }
    for tid, task in pilot_tasks.items():
        if "railway" in task.services:
            assert task.expected_date is not None, f"Railway task {tid} must set expected_date"
            assert task.expected_date == expected_dates[tid]
        else:
            assert task.expected_date is None
