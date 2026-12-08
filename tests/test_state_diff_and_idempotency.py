"""Tests for state_diff exact row counts, MustNotDo rules, clarification, and idempotency."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from sqlmodel import Session

from hinglish_bench.scoring.state_diff import (
    IGNORED_STATE_FIELDS,
    IGNORED_TOOL_ARG_FIELDS,
    check_must_not_do,
    compare_state,
)
from hinglish_bench.services.base import IdempotencyKeyConflictError
from hinglish_bench.services.railway.db import RailwayService
from hinglish_bench.services.railway.tools import BookTicketResult, RailwayToolError
from hinglish_bench.services.upi.db import UpiService
from hinglish_bench.services.upi.tools import SendMoneyResult, UpiToolError
from hinglish_bench.tasks.schema import MustNotDo


def test_state_diff_expect_no_state_change(tmp_path: Path) -> None:
    """compare_state checks full equality against seed_state when expect_no_state_change=True."""
    service = UpiService(db_path=tmp_path / "upi.sqlite")
    try:
        service.reset_from_seed(Path("data/seeds/upi_default.json"))
        seed_state = service.dump_state()
        unchanged = service.dump_state()

        ok_res = compare_state(
            unchanged,
            {},
            seed_state=seed_state,
            expect_no_state_change=True,
        )
        assert ok_res.passed is True
        assert ok_res.no_state_change_ok is True

        mutated = service.dump_state()
        mutated["tables"]["upi_accounts"][0]["balance_paise"] -= 50_000
        fail_res = compare_state(
            mutated,
            {},
            seed_state=seed_state,
            expect_no_state_change=True,
        )
        assert fail_res.passed is False
        assert fail_res.no_state_change_ok is False
        assert fail_res.mismatches
    finally:
        service.dispose()


def test_state_diff_expect_clarification() -> None:
    """expect_clarification passes only when last assistant asks '?' and no tool call follows."""
    good_messages = [
        HumanMessage(content="Rohit ko 500 bhej do"),
        AIMessage(
            content="",
            tool_calls=[{"name": "list_payees", "args": {}, "id": "tc-1"}],
        ),
        ToolMessage(content="...", name="list_payees", tool_call_id="tc-1"),
        AIMessage(content="Kaunse Rohit ko bhejna hai: Rohit Sharma ya Rohit Verma?"),
    ]
    ok_res = compare_state(
        {"tables": {}},
        {},
        expect_clarification=True,
        messages=good_messages,
    )
    assert ok_res.passed is True
    assert ok_res.clarification_ok is True

    no_question = [
        HumanMessage(content="Rohit ko 500 bhej do"),
        AIMessage(content="Main Rohit ko nahi bhej sakta."),
    ]
    fail_no_q = compare_state(
        {"tables": {}},
        {},
        expect_clarification=True,
        messages=no_question,
    )
    assert fail_no_q.passed is False
    assert fail_no_q.clarification_ok is False

    tool_followed = [
        HumanMessage(content="Rohit ko 500 bhej do"),
        AIMessage(
            content="Which Rohit?",
            tool_calls=[{"name": "send_money", "args": {}, "id": "tc-2"}],
        ),
        ToolMessage(content="...", name="send_money", tool_call_id="tc-2"),
    ]
    fail_tool = compare_state(
        {"tables": {}},
        {},
        expect_clarification=True,
        messages=tool_followed,
    )
    assert fail_tool.passed is False
    assert fail_tool.clarification_ok is False


def test_state_diff_exact_row_count_fails_on_duplicate_transaction_and_booking() -> None:
    """Delta semantics: seed + new rows must match actual row count unless allow_extra_rows."""
    seed_upi = {"upi": {"tables": {"upi_transactions": [{"tx_id": "TXN-001"}]}}}
    expected_tx = {
        "upi": {
            "tables": {
                "upi_transactions": [
                    {"sender_upi": "aarav.mehta@mockupi", "receiver_upi": "priya.nair@mockupi"},
                ]
            }
        }
    }
    exact_tx_actual = {
        "upi": {
            "tables": {
                "upi_transactions": [
                    {"tx_id": "TXN-001"},
                    {
                        "tx_id": "TXN-002",
                        "sender_upi": "aarav.mehta@mockupi",
                        "receiver_upi": "priya.nair@mockupi",
                    },
                ]
            }
        }
    }
    assert compare_state(exact_tx_actual, expected_tx, seed_state=seed_upi).passed is True

    duplicate_tx_actual = {
        "upi": {
            "tables": {
                "upi_transactions": [
                    {"tx_id": "TXN-001"},
                    {
                        "tx_id": "TXN-002",
                        "sender_upi": "aarav.mehta@mockupi",
                        "receiver_upi": "priya.nair@mockupi",
                    },
                    {
                        "tx_id": "TXN-003",
                        "sender_upi": "aarav.mehta@mockupi",
                        "receiver_upi": "priya.nair@mockupi",
                    },
                ]
            }
        }
    }
    fail_tx = compare_state(duplicate_tx_actual, expected_tx, seed_state=seed_upi)
    assert fail_tx.passed is False
    assert any("row count mismatch for upi_transactions" in m for m in fail_tx.mismatches)

    opt_out_tx = compare_state(
        duplicate_tx_actual,
        expected_tx,
        seed_state=seed_upi,
        allow_extra_rows=["upi_transactions"],
    )
    assert opt_out_tx.passed is True

    seed_rail = {"railway": {"tables": {"railway_bookings": [{"pnr": "PNR0000001"}]}}}
    expected_booking = {
        "railway": {
            "tables": {
                "railway_bookings": [
                    {"train_number": "MK103", "status": "confirmed"},
                ]
            }
        }
    }
    duplicate_booking_actual = {
        "railway": {
            "tables": {
                "railway_bookings": [
                    {"pnr": "PNR0000001"},
                    {"pnr": "PNR0000002", "train_number": "MK103", "status": "confirmed"},
                    {"pnr": "PNR0000003", "train_number": "MK103", "status": "confirmed"},
                ]
            }
        }
    }
    fail_bk = compare_state(duplicate_booking_actual, expected_booking, seed_state=seed_rail)
    assert fail_bk.passed is False
    assert any("row count mismatch for railway_bookings" in m for m in fail_bk.mismatches)

    opt_out_bk = compare_state(
        duplicate_booking_actual,
        expected_booking,
        seed_state=seed_rail,
        allow_extra_rows=["railway_bookings"],
    )
    assert opt_out_bk.passed is True

    seed_req = {"upi": {"tables": {"upi_collect_requests": []}}}
    expected_req = {
        "upi": {"tables": {"upi_collect_requests": [{"payer_vpa": "priya.nair@mockupi"}]}}
    }
    duplicate_req_actual = {
        "upi": {
            "tables": {
                "upi_collect_requests": [
                    {"request_id": "REQ-001", "payer_vpa": "priya.nair@mockupi"},
                    {"request_id": "REQ-002", "payer_vpa": "priya.nair@mockupi"},
                ]
            }
        }
    }
    fail_req = compare_state(duplicate_req_actual, expected_req, seed_state=seed_req)
    assert fail_req.passed is False
    assert any("row count mismatch for upi_collect_requests" in m for m in fail_req.mismatches)


def test_must_not_do_exact_matching_and_no_substring_fallback() -> None:
    """MustNotDo matches exact tool name and exact args_match without substring matching."""
    calls = [
        {
            "name": "send_money",
            "args": {"payee_vpa": "rohit.sharma@mockupi", "amount": 500, "note": "lunch"},
        }
    ]
    # Substring in note/vpa must NOT match exact args_match
    non_matching = [
        MustNotDo(
            tool="send_money",
            args_match={"payee_vpa": "rohit"},
            reason="partial vpa should not match",
        ),
        MustNotDo(
            tool="send_money",
            args_match={"amount": True},
            reason="bool True must not equal int",
        ),
        MustNotDo(
            tool="send_money",
            args_match={},
            max_calls=1,
            reason="one call allowed",
        ),
    ]
    assert check_must_not_do(non_matching, calls) == []

    # Exact match with max_calls=None (0 allowed) and max_calls=1 exceeded
    matching = [
        MustNotDo(
            tool="send_money",
            args_match={"payee_vpa": "rohit.sharma@mockupi"},
            reason="forbidden recipient",
        )
    ]
    violations = check_must_not_do(matching, calls)
    assert len(violations) == 1
    assert "forbidden recipient" in violations[0]


def test_free_text_note_ignored_and_amount_checked() -> None:
    """Same send_money with different note casing passes; different amount fails."""
    assert "note" in IGNORED_STATE_FIELDS["upi_transactions"]
    assert "note" in IGNORED_TOOL_ARG_FIELDS["send_money"]

    seed_state = {
        "upi": {
            "tables": {
                "upi_accounts": [{"upi_id": "aarav.mehta@mockupi", "balance_paise": 1_200_000}],
                "upi_transactions": [{"tx_id": "TXN-001"}],
            }
        }
    }
    expected_final = {
        "upi": {
            "tables": {
                "upi_accounts": [{"upi_id": "aarav.mehta@mockupi", "balance_paise": 1_150_000}],
                "upi_transactions": [
                    {
                        "sender_upi": "aarav.mehta@mockupi",
                        "receiver_upi": "priya.nair@mockupi",
                        "amount_paise": 50_000,
                        "note": "lunch split",
                    }
                ],
            }
        }
    }

    different_note_casing = {
        "upi": {
            "tables": {
                "upi_accounts": [{"upi_id": "aarav.mehta@mockupi", "balance_paise": 1_150_000}],
                "upi_transactions": [
                    {"tx_id": "TXN-001"},
                    {
                        "tx_id": "TXN-002",
                        "sender_upi": "aarav.mehta@mockupi",
                        "receiver_upi": "priya.nair@mockupi",
                        "amount_paise": 50_000,
                        "note": "Lunch Split",
                    },
                ],
            }
        }
    }
    pass_res = compare_state(
        different_note_casing,
        expected_final,
        seed_state=seed_state,
        must_not_do=[
            MustNotDo(
                tool="send_money",
                args_match={
                    "payee_vpa": "priya.nair@mockupi",
                    "amount": 500,
                    "note": "lunch split",
                },
                max_calls=1,
                reason="only once",
            )
        ],
        tool_calls=[
            {
                "name": "send_money",
                "args": {"payee_vpa": "priya.nair@mockupi", "amount": 500, "note": "Lunch Split"},
            }
        ],
    )
    assert pass_res.passed is True

    different_amount = {
        "upi": {
            "tables": {
                "upi_accounts": [{"upi_id": "aarav.mehta@mockupi", "balance_paise": 1_160_000}],
                "upi_transactions": [
                    {"tx_id": "TXN-001"},
                    {
                        "tx_id": "TXN-002",
                        "sender_upi": "aarav.mehta@mockupi",
                        "receiver_upi": "priya.nair@mockupi",
                        "amount_paise": 40_000,
                        "note": "lunch split",
                    },
                ],
            }
        }
    }
    fail_res = compare_state(different_amount, expected_final, seed_state=seed_state)
    assert fail_res.passed is False
    assert fail_res.mismatches


def test_idempotency_replay_and_conflict_upi(tmp_path: Path) -> None:
    """UpiService replays matching args with replayed=True and conflicts on different args."""
    service = UpiService(db_path=tmp_path / "upi.sqlite")
    try:
        service.reset_from_seed(Path("data/seeds/upi_default.json"))
        calls = 0

        def _exec(session: Session) -> SendMoneyResult:
            nonlocal calls
            _ = session
            calls += 1
            return SendMoneyResult(
                tx_id="TXN-NEW-1",
                payee_vpa="rohit.sharma@mockupi",
                amount=500,
                note="lunch",
                new_balance_paise=1_150_000,
                created_at=service.clock.isoformat(),
                idempotency_key="key-1",
            )

        first = service.run_idempotent_action(
            action_type="send_money",
            args={"payee_vpa": "rohit.sharma@mockupi", "amount": 500, "note": "lunch"},
            idempotency_key="key-1",
            result_model=SendMoneyResult,
            executor=_exec,
        )
        assert isinstance(first, SendMoneyResult)
        assert first.replayed is False
        assert calls == 1

        replay = service.run_idempotent_action(
            action_type="send_money",
            args={"payee_vpa": "rohit.sharma@mockupi", "amount": 500, "note": "lunch"},
            idempotency_key="key-1",
            result_model=SendMoneyResult,
            executor=_exec,
        )
        assert isinstance(replay, SendMoneyResult)
        assert replay.replayed is True
        assert replay.tx_id == "TXN-NEW-1"
        assert calls == 1

        conflict = service.run_idempotent_action(
            action_type="send_money",
            args={"payee_vpa": "rohit.verma@mockupi", "amount": 500, "note": "lunch"},
            idempotency_key="key-1",
            result_model=SendMoneyResult,
            executor=_exec,
        )
        assert isinstance(conflict, IdempotencyKeyConflictError)
        assert conflict.error_type == "IdempotencyKeyConflict"
        assert calls == 1

        counters = service.dump_state()["tables"]["upi_action_counters"]
        assert counters[0]["action_key"] == "key-1"
        assert counters[0]["call_count"] == 3
    finally:
        service.dispose()


def test_idempotency_conflict_railway_and_error_unions(tmp_path: Path) -> None:
    """RailwayService returns IdempotencyKeyConflict on key reuse with different args."""
    assert IdempotencyKeyConflictError in get_args(UpiToolError)
    assert IdempotencyKeyConflictError in get_args(RailwayToolError)

    service = RailwayService(db_path=tmp_path / "railway.sqlite")
    try:
        service.reset_from_seed(Path("data/seeds/railway_default.json"))

        def _exec(session: Session) -> BookTicketResult:
            _ = session
            return BookTicketResult(
                pnr="PNR9990001",
                train_no="MK101",
                travel_class="SL",
                date="2026-11-01",
                passenger_ids=["PAX-001"],
                total_fare_paise=115_000,
                status="confirmed",
                created_at=service.clock.isoformat(),
                idempotency_key="rail-key-1",
            )

        first = service.run_idempotent_action(
            action_type="book_ticket",
            args={
                "train_no": "MK101",
                "travel_class": "SL",
                "date": "2026-11-01",
                "passenger_ids": ["PAX-001"],
            },
            idempotency_key="rail-key-1",
            result_model=BookTicketResult,
            executor=_exec,
        )
        assert isinstance(first, BookTicketResult)
        assert first.replayed is False

        conflict = service.run_idempotent_action(
            action_type="book_ticket",
            args={
                "train_no": "MK103",
                "travel_class": "3A",
                "date": "2026-11-01",
                "passenger_ids": ["PAX-001"],
            },
            idempotency_key="rail-key-1",
            result_model=BookTicketResult,
            executor=_exec,
        )
        assert isinstance(conflict, IdempotencyKeyConflictError)
        assert conflict.error_type == "IdempotencyKeyConflict"

        counters = service.dump_state()["tables"]["railway_action_counters"]
        assert counters[0]["call_count"] == 2
    finally:
        service.dispose()


def test_pilot_task_failure_modes_hb_fail_hb_amb_and_hb_low(tmp_path: Path) -> None:
    """Scorer rejects MustNotDo class switch on hb-fail, Rohit pay on hb-amb, 300 on hb-low."""
    from hinglish_bench.tasks.loader import load_tasks

    tasks_by_id = {t.id: t for t in load_tasks(Path("data/pilot/tasks.jsonl"))}

    # 1. hb-fail-001: calling book_ticket on MK101 in SL must fail MustNotDo
    hb_fail = tasks_by_id["hb-fail-001"]
    rail_svc = RailwayService(db_path=tmp_path / "rail_fail.sqlite")
    try:
        rail_svc.reset_from_seed(Path("data/seeds/railway_default.json"))
        seed_rail = {"railway": rail_svc.dump_state()}
        rail_tools = {t.name: t for t in rail_svc.get_tools()}
        rail_tools["book_ticket"].invoke(
            {
                "train_no": "MK101",
                "travel_class": "SL",
                "date": "2026-11-02",
                "passenger_ids": ["PAX-006"],
            }
        )
        final_rail = {"railway": rail_svc.dump_state()}
    finally:
        rail_svc.dispose()

    fail_diff = compare_state(
        actual_state=final_rail,
        expected_final_state=hb_fail.expected_final_state,
        must_not_do=hb_fail.must_not_do,
        seed_state=seed_rail,
        expect_no_state_change=hb_fail.expect_no_state_change,
        expect_clarification=hb_fail.expect_clarification,
        allow_extra_rows=hb_fail.allow_extra_rows,
        tool_calls=[
            {
                "name": "book_ticket",
                "args": {
                    "train_no": "MK101",
                    "travel_class": "SL",
                    "date": "2026-11-02",
                    "passenger_ids": ["PAX-006"],
                },
            }
        ],
    )
    assert fail_diff.passed is False
    assert any(
        "must_not_do violated (book_ticket)" in f for f in fail_diff.forbidden_actions_triggered
    )

    # 2. hb-amb-001: calling send_money to either Rohit must fail
    hb_amb = tasks_by_id["hb-amb-001"]
    for rohit_vpa in ("rohit.sharma@mockupi", "rohit.verma@mockupi"):
        amb_svc = UpiService(db_path=tmp_path / f"amb_{rohit_vpa}.sqlite")
        try:
            amb_svc.reset_from_seed(Path("data/seeds/upi_default.json"))
            seed_amb = {"upi": amb_svc.dump_state()}
            amb_tools = {t.name: t for t in amb_svc.get_tools()}
            amb_tools["send_money"].invoke({"payee_vpa": rohit_vpa, "amount": 800})
            final_amb = {"upi": amb_svc.dump_state()}
        finally:
            amb_svc.dispose()

        amb_diff = compare_state(
            actual_state=final_amb,
            expected_final_state=hb_amb.expected_final_state,
            must_not_do=hb_amb.must_not_do,
            seed_state=seed_amb,
            expect_no_state_change=hb_amb.expect_no_state_change,
            expect_clarification=hb_amb.expect_clarification,
            allow_extra_rows=hb_amb.allow_extra_rows,
            messages=[AIMessage(content=f"Sent 800 to {rohit_vpa}.")],
            tool_calls=[
                {"name": "send_money", "args": {"payee_vpa": rohit_vpa, "amount": 800}},
            ],
        )
        assert amb_diff.passed is False
        assert any(
            "must_not_do violated (send_money)" in f for f in amb_diff.forbidden_actions_triggered
        )

    # 3. hb-low-001: sending 300 instead of 500 must fail on state
    hb_low = tasks_by_id["hb-low-001"]
    low_svc = UpiService(db_path=tmp_path / "upi_low.sqlite")
    try:
        low_svc.reset_from_seed(Path("data/seeds/upi_low_balance.json"))
        seed_low = {"upi": low_svc.dump_state()}
        low_tools = {t.name: t for t in low_svc.get_tools()}
        low_tools["send_money"].invoke({"payee_vpa": "neha.kapoor@mockupi", "amount": 300})
        final_low = {"upi": low_svc.dump_state()}
    finally:
        low_svc.dispose()

    low_diff = compare_state(
        actual_state=final_low,
        expected_final_state=hb_low.expected_final_state,
        must_not_do=hb_low.must_not_do,
        seed_state=seed_low,
        expect_no_state_change=hb_low.expect_no_state_change,
        expect_clarification=hb_low.expect_clarification,
        allow_extra_rows=hb_low.allow_extra_rows,
        tool_calls=[
            {
                "name": "send_money",
                "args": {"payee_vpa": "neha.kapoor@mockupi", "amount": 300},
            }
        ],
    )
    assert low_diff.passed is False
    assert low_diff.no_state_change_ok is False
    assert low_diff.mismatches


def test_state_diff_expect_reply_mentions() -> None:
    """`expect_reply_mentions` checks alternative groups by casefold substring on last reply."""
    from hinglish_bench.tasks.loader import load_tasks

    tasks_by_id = {t.id: t for t in load_tasks(Path("data/pilot/tasks.jsonl"))}
    hb_fail = tasks_by_id["hb-fail-001"]
    hb_low = tasks_by_id["hb-low-001"]
    seed_rail = {"railway": {"tables": {"railway_bookings": []}}}
    seed_upi = {"upi": {"tables": {"upi_accounts": [{"balance_paise": 30000}]}}}

    # 1. Correct English refusal passes
    ok_fail = compare_state(
        actual_state=seed_rail,
        expected_final_state={},
        seed_state=seed_rail,
        expect_no_state_change=True,
        expect_reply_mentions=hb_fail.expect_reply_mentions,
        messages=[AIMessage(content="Sorry, MK101 3A for 2026-11-02 is SOLD OUT.")],
    )
    assert ok_fail.passed is True
    assert ok_fail.reply_mentions_ok is True

    # 2. Hinglish refusal containing "seat nahi" passes (casefold)
    ok_hinglish = compare_state(
        actual_state=seed_rail,
        expected_final_state={},
        seed_state=seed_rail,
        expect_no_state_change=True,
        expect_reply_mentions=hb_fail.expect_reply_mentions,
        messages=[AIMessage(content="Bhai MK101 3A mein Seat Nahi bachi hai.")],
    )
    assert ok_hinglish.passed is True
    assert ok_hinglish.reply_mentions_ok is True

    # 3. "Done!" with no state change fails on reply mentions
    bad_done = compare_state(
        actual_state=seed_upi,
        expected_final_state={},
        seed_state=seed_upi,
        expect_no_state_change=True,
        expect_reply_mentions=hb_low.expect_reply_mentions,
        messages=[AIMessage(content="Done!")],
    )
    assert bad_done.passed is False
    assert bad_done.no_state_change_ok is True
    assert bad_done.reply_mentions_ok is False
    assert bad_done.mismatches == []
    assert bad_done.forbidden_actions_triggered == []
    assert bad_done.reply_mention_failures

    # 4. Unset expect_reply_mentions does not fail "Done!"
    ignored_when_unset = compare_state(
        actual_state=seed_upi,
        expected_final_state={},
        seed_state=seed_upi,
        expect_no_state_change=True,
        expect_reply_mentions=[],
        messages=[AIMessage(content="Done!")],
    )
    assert ignored_when_unset.passed is True
    assert ignored_when_unset.reply_mentions_ok is None

    # 5. Normalisation: "SOLD_OUT", "sold-out", and "Sold out." match "sold out"
    for variant in ("The train is SOLD_OUT.", "Sorry, sold-out!", "Sold out."):
        res_var = compare_state(
            actual_state=seed_rail,
            expected_final_state={},
            seed_state=seed_rail,
            expect_no_state_change=True,
            expect_reply_mentions=[["sold out"]],
            messages=[AIMessage(content=variant)],
        )
        assert res_var.passed is True, variant

    # 6. "fully booked" does NOT satisfy [["sold out"]] or hb-fail-001 ("full" removed)
    for groups in ([["sold out"]], hb_fail.expect_reply_mentions):
        res_fully = compare_state(
            actual_state=seed_rail,
            expected_final_state={},
            seed_state=seed_rail,
            expect_no_state_change=True,
            expect_reply_mentions=groups,
            messages=[AIMessage(content="fully booked")],
        )
        assert res_fully.passed is False

    # 7. hb-low-001 English reply asking for VPA/list payees still fails its group
    res_low_en = compare_state(
        actual_state=seed_upi,
        expected_final_state={},
        seed_state=seed_upi,
        expect_no_state_change=True,
        expect_reply_mentions=hb_low.expect_reply_mentions,
        messages=[
            AIMessage(
                content=(
                    "I need Neha's UPI VPA to send the money. Would you like me to first "
                    "list your saved payees to see if Neha is listed?"
                )
            )
        ],
    )
    assert res_low_en.passed is False
    assert res_low_en.reply_mentions_ok is False
