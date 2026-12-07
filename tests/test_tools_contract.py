"""Contract tests for tool names, rupee args, idempotency replay, and system prompt."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import BaseModel, ValidationError

from hinglish_bench.harness.graph import SYSTEM_PROMPT_TEMPLATE, build_system_prompt
from hinglish_bench.services.base import FrozenClock
from hinglish_bench.services.railway.db import RailwayService
from hinglish_bench.services.railway.tools import (
    RAILWAY_TOOL_NAMES,
    BookTicketResult,
    CancelTicketResult,
    RailwayToolError,
)
from hinglish_bench.services.upi.db import UpiService
from hinglish_bench.services.upi.tools import (
    UPI_TOOL_NAMES,
    RequestMoneyArgs,
    RequestMoneyResult,
    SendMoneyArgs,
    SendMoneyResult,
    UpiToolError,
)
from hinglish_bench.tasks.schema import RailwayToolName, UpiToolName


def _extract_error_types(union_type: Any) -> set[str]:
    types: set[str] = set()
    for err_cls in get_args(union_type):
        field = err_cls.model_fields["error_type"]
        types.update(get_args(field.annotation))
    return types


def test_upi_tool_names_and_schemas_match_contract(tmp_path: Path) -> None:
    """UpiService exposes exact tool names, integer rupee args, and replay fields."""
    service = UpiService(db_path=tmp_path / "upi.sqlite")
    tools = {tool.name: tool for tool in service.get_tools()}

    assert tuple(tools.keys()) == UPI_TOOL_NAMES
    assert set(tools.keys()) == set(get_args(UpiToolName))

    for mutating_tool in ("send_money", "request_money"):
        schema_cls = tools[mutating_tool].get_input_schema()
        assert issubclass(schema_cls, BaseModel)
        assert "idempotency_key" in schema_cls.model_fields

    assert "replayed" in SendMoneyResult.model_fields
    assert "replayed" in RequestMoneyResult.model_fields
    assert "DuplicateIdempotencyKey" not in _extract_error_types(UpiToolError)

    valid_send = SendMoneyArgs(payee_vpa="rohit.sharma@mockupi", amount=500, note="lunch")
    assert valid_send.amount == 500
    valid_req = RequestMoneyArgs(payer_vpa="priya.nair@mockupi", amount=250)
    assert valid_req.amount == 250

    with pytest.raises(ValidationError):
        SendMoneyArgs.model_validate({"payee_vpa": "rohit.sharma@mockupi", "amount": 12.5})


def test_railway_tool_names_and_schemas_match_contract(tmp_path: Path) -> None:
    """RailwayService exposes exact tools, seed-derived descriptions, and replay fields."""
    service = RailwayService(db_path=tmp_path / "railway.sqlite")
    service.reset_from_seed(Path("data/seeds/railway_default.json"))
    try:
        tools = {tool.name: tool for tool in service.get_tools()}

        assert tuple(tools.keys()) == RAILWAY_TOOL_NAMES
        assert set(tools.keys()) == set(get_args(RailwayToolName))

        seed_data = json.loads(Path("data/seeds/railway_default.json").read_text(encoding="utf-8"))
        for tool_name in ("search_trains", "get_fare", "check_availability", "book_ticket"):
            desc = tools[tool_name].description
            for station in seed_data["stations"]:
                expected_label = (
                    f"{station['station_code']} = {station['station_name']} ({station['city']})"
                )
                assert expected_label in desc
            for travel_class in ("SL", "3A", "2A"):
                assert travel_class in desc

        for mutating_tool in ("book_ticket", "cancel_ticket"):
            schema_cls = tools[mutating_tool].get_input_schema()
            assert issubclass(schema_cls, BaseModel)
            assert "idempotency_key" in schema_cls.model_fields

        assert "replayed" in BookTicketResult.model_fields
        assert "replayed" in CancelTicketResult.model_fields
        assert "DuplicateIdempotencyKey" not in _extract_error_types(RailwayToolError)
    finally:
        service.dispose()


def test_shared_system_prompt_includes_frozen_date_and_weekday() -> None:
    """The shared system prompt injects frozen today/tomorrow ISO dates, weekday, and IST."""
    clock = FrozenClock("2026-11-01T10:00:00+05:30")
    assert clock.now().tzinfo is not None
    assert str(clock.now().tzinfo) == "Asia/Kolkata"
    prompt = build_system_prompt(clock)
    assert "2026-11-01" in prompt
    assert "Sunday" in prompt
    assert "IST" in prompt
    assert "Tomorrow is 2026-11-02." in prompt
    assert (
        "If a request is ambiguous, or an action fails or cannot be completed as asked, "
        "tell the user and ask how to proceed instead of guessing or substituting a different "
        "action." in prompt
    )
    assert "{today_date}" in SYSTEM_PROMPT_TEMPLATE
    assert "{tomorrow_date}" in SYSTEM_PROMPT_TEMPLATE
    assert "{weekday}" in SYSTEM_PROMPT_TEMPLATE
