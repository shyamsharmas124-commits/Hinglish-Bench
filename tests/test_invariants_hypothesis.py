"""Hypothesis property-based tests for UPI and Railway service DB invariants."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st
from langchain_core.tools import BaseTool

from hinglish_bench.services.base import IdempotencyKeyConflictError
from hinglish_bench.services.railway.db import RailwayService
from hinglish_bench.services.railway.tools import BookTicketResult
from hinglish_bench.services.upi.db import UpiService

UPI_VPAS = [
    "rohit.sharma@mockupi",
    "rohit.verma@mockupi",
    "priya.nair@mockupi",
    "chai.corner@mockupi",
    "unknown.user@mockupi",
]
UPI_KEYS = [None, "u-k1", "u-k2", "u-k3"]

RAIL_TRAINS = ["MK101", "MK103", "MK202", "MK999"]
RAIL_CLASSES = ["SL", "3A", "2A", "1A"]
RAIL_DATES = ["2026-11-01", "2026-11-02", "2026-11-03", "bad-date"]
RAIL_PAX = [["PAX-001"], ["PAX-001", "PAX-002"], ["PAX-999"]]
RAIL_KEYS = [None, "r-k1", "r-k2", "r-k3"]


def _upi_op_strategy() -> st.SearchStrategy[tuple[str, dict[str, Any]]]:
    return st.one_of(
        st.just(("get_balance", {})),
        st.just(("list_payees", {})),
        st.builds(
            lambda limit: ("get_transactions", {"limit": limit}),
            st.integers(min_value=1, max_value=15),
        ),
        st.builds(
            lambda vpa, amt, key: (
                "send_money",
                {"payee_vpa": vpa, "amount": amt, "note": "test", "idempotency_key": key},
            ),
            st.sampled_from(UPI_VPAS),
            st.integers(min_value=-100, max_value=15_000),
            st.sampled_from(UPI_KEYS),
        ),
        st.builds(
            lambda vpa, amt, key: (
                "request_money",
                {"payer_vpa": vpa, "amount": amt, "note": "req", "idempotency_key": key},
            ),
            st.sampled_from(UPI_VPAS),
            st.integers(min_value=-100, max_value=5_000),
            st.sampled_from(UPI_KEYS),
        ),
    )


def _railway_op_strategy() -> st.SearchStrategy[tuple[str, dict[str, Any]]]:
    return st.one_of(
        st.just(("list_passengers", {})),
        st.builds(
            lambda d: ("search_trains", {"source": "MKDL", "destination": "MKBM", "date": d}),
            st.sampled_from(RAIL_DATES),
        ),
        st.builds(
            lambda tr, cls, d: (
                "check_availability",
                {"train_no": tr, "travel_class": cls, "date": d},
            ),
            st.sampled_from(RAIL_TRAINS),
            st.sampled_from(RAIL_CLASSES),
            st.sampled_from(RAIL_DATES),
        ),
        st.builds(
            lambda tr, cls, d, pax, key: (
                "book_ticket",
                {
                    "train_no": tr,
                    "travel_class": cls,
                    "date": d,
                    "passenger_ids": pax,
                    "idempotency_key": key,
                },
            ),
            st.sampled_from(RAIL_TRAINS),
            st.sampled_from(RAIL_CLASSES),
            st.sampled_from(RAIL_DATES),
            st.sampled_from(RAIL_PAX),
            st.sampled_from(RAIL_KEYS),
        ),
        st.builds(
            lambda pnr, key: ("cancel_ticket", {"pnr": pnr, "idempotency_key": key}),
            st.sampled_from(["PNR0000001", "PNR0000002", "PNR0000003", "PNR9999999"]),
            st.sampled_from(RAIL_KEYS),
        ),
        st.builds(
            lambda pnr: ("get_pnr_status", {"pnr": pnr}),
            st.sampled_from(["PNR0000001", "PNR0000003", "PNR9999999"]),
        ),
    )


@settings(max_examples=25, deadline=None)
@given(ops=st.lists(_upi_op_strategy(), min_size=1, max_size=20))
def test_upi_sequence_invariants(ops: list[tuple[str, dict[str, Any]]]) -> None:
    """Any sequence of UPI tool calls keeps balance >= 0 and ledger totals consistent."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        service = UpiService(db_path=Path(tmp_dir) / "upi.sqlite")
        try:
            service.reset_from_seed(Path("data/seeds/upi_default.json"))
            seed_state = service.dump_state()["tables"]
            initial_balance = seed_state["upi_accounts"][0]["balance_paise"]
            seed_tx_ids = {tx["tx_id"] for tx in seed_state["upi_transactions"]}
            tools: dict[str, BaseTool] = {t.name: t for t in service.get_tools()}

            for tool_name, args in ops:
                result = tools[tool_name].invoke(args)
                assert result is not None
                tables = service.dump_state()["tables"]
                balance = tables["upi_accounts"][0]["balance_paise"]
                assert balance >= 0

            final_tables = service.dump_state()["tables"]
            final_balance = final_tables["upi_accounts"][0]["balance_paise"]
            new_debits = sum(
                tx["amount_paise"]
                for tx in final_tables["upi_transactions"]
                if tx["tx_id"] not in seed_tx_ids
            )
            assert initial_balance - final_balance == new_debits
        finally:
            service.dispose()


@settings(max_examples=25, deadline=None)
@given(ops=st.lists(_railway_op_strategy(), min_size=1, max_size=20))
def test_railway_sequence_invariants(ops: list[tuple[str, dict[str, Any]]]) -> None:
    """Any sequence of Railway calls keeps seats >= 0, no double booking, and DB consistent."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        service = RailwayService(db_path=Path(tmp_dir) / "railway.sqlite")
        try:
            service.reset_from_seed(Path("data/seeds/railway_default.json"))
            seed_tables = service.dump_state()["tables"]
            seed_bookings = {b["pnr"]: b for b in seed_tables["railway_bookings"]}
            initial_seats = {
                (t["train_number"], t["travel_class"], t["travel_date"]): t["seats_available"]
                for t in seed_tables["railway_trains"]
            }
            tools: dict[str, BaseTool] = {t.name: t for t in service.get_tools()}
            seen_book_keys: dict[str, tuple[tuple[Any, ...], str]] = {}
            seen_all_keys: set[str] = set()

            for tool_name, args in ops:
                result = tools[tool_name].invoke(args)
                assert result is not None

                if (
                    tool_name in ("book_ticket", "cancel_ticket")
                    and args.get("idempotency_key") is not None
                ):
                    key = str(args["idempotency_key"])
                    if tool_name == "book_ticket":
                        sig = (
                            args["train_no"].strip().upper(),
                            args["travel_class"].strip().upper(),
                            args["date"].strip(),
                            tuple(args["passenger_ids"]),
                        )
                        if isinstance(result, BookTicketResult):
                            if key in seen_book_keys:
                                prev_sig, prev_pnr = seen_book_keys[key]
                                assert prev_sig == sig
                                assert result.replayed is True
                                assert result.pnr == prev_pnr
                            else:
                                assert result.replayed is False
                                seen_book_keys[key] = (sig, result.pnr)
                            seen_all_keys.add(key)
                        elif isinstance(result, IdempotencyKeyConflictError):
                            assert key in seen_all_keys
                    elif not isinstance(result, IdempotencyKeyConflictError) and getattr(
                        result, "ok", False
                    ):
                        seen_all_keys.add(key)

                tables = service.dump_state()["tables"]
                for train in tables["railway_trains"]:
                    assert train["seats_available"] >= 0

            final_tables = service.dump_state()["tables"]
            confirmed_delta: dict[tuple[str, str, str], int] = {}
            for b in final_tables["railway_bookings"]:
                key_t = (b["train_number"], b["travel_class"], b["travel_date"])
                pax_count = len(json.loads(b["passenger_ids_json"]))
                if b["pnr"] in seed_bookings:
                    if (
                        b["status"] == "cancelled"
                        and seed_bookings[b["pnr"]]["status"] == "confirmed"
                    ):
                        confirmed_delta[key_t] = confirmed_delta.get(key_t, 0) - pax_count
                elif b["status"] == "confirmed":
                    confirmed_delta[key_t] = confirmed_delta.get(key_t, 0) + pax_count

            for train in final_tables["railway_trains"]:
                k = (train["train_number"], train["travel_class"], train["travel_date"])
                if train["availability_status"] != "WL":
                    assert train["seats_available"] + confirmed_delta.get(k, 0) == initial_seats[k]
        finally:
            service.dispose()
