"""Tests for all 5 UPI tools: success, typed errors, idempotency replay, and read-only safety."""

from __future__ import annotations

from pathlib import Path

from langchain_core.tools import BaseTool

from hinglish_bench.services.base import IdempotencyKeyConflictError, InvalidDateError
from hinglish_bench.services.upi.db import UpiService
from hinglish_bench.services.upi.tools import (
    GetBalanceResult,
    GetTransactionsResult,
    InsufficientBalanceError,
    InvalidAmountError,
    ListPayeesResult,
    RequestMoneyResult,
    SendMoneyResult,
    UnknownPayeeError,
    UnknownPayerError,
)


def _tools_by_name(service: UpiService) -> dict[str, BaseTool]:
    return {t.name: t for t in service.get_tools()}


def test_upi_read_tools_do_not_mutate_seed_state(tmp_path: Path) -> None:
    """Calling every UPI read tool leaves SQLite state identical to the seed."""
    service = UpiService(db_path=tmp_path / "upi.sqlite")
    try:
        service.reset_from_seed(Path("data/seeds/upi_default.json"))
        seed_state = service.dump_state()
        tools = _tools_by_name(service)

        bal = tools["get_balance"].invoke({})
        assert isinstance(bal, GetBalanceResult)
        assert bal.upi_id == "aarav.mehta@mockupi"
        assert bal.balance_paise == 1_200_000

        payees = tools["list_payees"].invoke({})
        assert isinstance(payees, ListPayeesResult)
        assert len(payees.payees) == 8

        txs_all = tools["get_transactions"].invoke({"limit": 5})
        assert isinstance(txs_all, GetTransactionsResult)
        assert len(txs_all.transactions) == 5

        txs_since = tools["get_transactions"].invoke({"limit": 20, "since": "2026-10-29"})
        assert isinstance(txs_since, GetTransactionsResult)
        assert len(txs_since.transactions) == 3

        bad_date = tools["get_transactions"].invoke({"since": "not-a-date"})
        assert isinstance(bad_date, InvalidDateError)

        assert service.dump_state() == seed_state
    finally:
        service.dispose()


def test_send_money_success_errors_and_replay(tmp_path: Path) -> None:
    """send_money handles rupees->paise storage, errors, replay, and key conflict."""
    service = UpiService(db_path=tmp_path / "upi.sqlite")
    try:
        service.reset_from_seed(Path("data/seeds/upi_default.json"))
        tools = _tools_by_name(service)
        send_money = tools["send_money"]

        bad_zero = send_money.invoke({"payee_vpa": "rohit.sharma@mockupi", "amount": 0})
        assert isinstance(bad_zero, InvalidAmountError)

        bad_neg = send_money.invoke({"payee_vpa": "rohit.sharma@mockupi", "amount": -50})
        assert isinstance(bad_neg, InvalidAmountError)

        unknown = send_money.invoke({"payee_vpa": "nobody@mockupi", "amount": 100})
        assert isinstance(unknown, UnknownPayeeError)

        too_much = send_money.invoke({"payee_vpa": "rohit.sharma@mockupi", "amount": 15_000})
        assert isinstance(too_much, InsufficientBalanceError)

        first = send_money.invoke(
            {
                "payee_vpa": "rohit.sharma@mockupi",
                "amount": 500,
                "note": "dinner",
                "idempotency_key": "pay-1",
            }
        )
        assert isinstance(first, SendMoneyResult)
        assert first.replayed is False
        assert first.amount == 500
        assert first.new_balance_paise == 1_150_000

        replay = send_money.invoke(
            {
                "payee_vpa": "rohit.sharma@mockupi",
                "amount": 500,
                "note": "dinner",
                "idempotency_key": "pay-1",
            }
        )
        assert isinstance(replay, SendMoneyResult)
        assert replay.replayed is True
        assert replay.tx_id == first.tx_id
        assert replay.new_balance_paise == 1_150_000

        conflict = send_money.invoke(
            {
                "payee_vpa": "rohit.verma@mockupi",
                "amount": 500,
                "note": "dinner",
                "idempotency_key": "pay-1",
            }
        )
        assert isinstance(conflict, IdempotencyKeyConflictError)

        state = service.dump_state()["tables"]
        assert state["upi_accounts"][0]["balance_paise"] == 1_150_000
        assert len(state["upi_transactions"]) == 11
        assert state["upi_action_counters"][0]["call_count"] == 3
    finally:
        service.dispose()


def test_request_money_success_errors_and_replay(tmp_path: Path) -> None:
    """request_money handles success, typed errors, replay, and key conflict."""
    service = UpiService(db_path=tmp_path / "upi.sqlite")
    try:
        service.reset_from_seed(Path("data/seeds/upi_default.json"))
        tools = _tools_by_name(service)
        request_money = tools["request_money"]

        bad_amt = request_money.invoke({"payer_vpa": "priya.nair@mockupi", "amount": 0})
        assert isinstance(bad_amt, InvalidAmountError)

        unknown = request_money.invoke({"payer_vpa": "ghost@mockupi", "amount": 200})
        assert isinstance(unknown, UnknownPayerError)

        first = request_money.invoke(
            {
                "payer_vpa": "priya.nair@mockupi",
                "amount": 300,
                "note": "cab split",
                "idempotency_key": "req-1",
            }
        )
        assert isinstance(first, RequestMoneyResult)
        assert first.replayed is False
        assert first.amount == 300
        assert first.status == "pending"

        replay = request_money.invoke(
            {
                "payer_vpa": "priya.nair@mockupi",
                "amount": 300,
                "note": "cab split",
                "idempotency_key": "req-1",
            }
        )
        assert isinstance(replay, RequestMoneyResult)
        assert replay.replayed is True
        assert replay.request_id == first.request_id

        conflict = request_money.invoke(
            {
                "payer_vpa": "priya.nair@mockupi",
                "amount": 400,
                "note": "cab split",
                "idempotency_key": "req-1",
            }
        )
        assert isinstance(conflict, IdempotencyKeyConflictError)

        state = service.dump_state()["tables"]
        assert len(state["upi_collect_requests"]) == 1
        assert state["upi_collect_requests"][0]["amount_paise"] == 30_000
        assert state["upi_action_counters"][0]["call_count"] == 3
    finally:
        service.dispose()
