"""Tests for deterministic failure_cause classification, score CLI display, and report counts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from hinglish_bench.cli import app
from hinglish_bench.harness.trajectory import (
    Language,
    RunStatus,
    StateDumpRecord,
    TrajectoryRecord,
    write_state_dump,
    write_trajectory,
)
from hinglish_bench.scoring.report import BenchmarkReport, format_report_markdown, generate_report
from hinglish_bench.scoring.state_diff import FAILURE_CAUSES, score_trajectory_dir
from hinglish_bench.tasks.schema import Task


def _railway_seed() -> dict[str, Any]:
    return {
        "railway": {
            "tables": {
                "railway_stations": [
                    {"station_code": "MKDL", "station_name": "Delhi Junction", "city": "Delhi"},
                    {"station_code": "MKJP", "station_name": "Jaipur Central", "city": "Jaipur"},
                    {"station_code": "MKBL", "station_name": "Bengaluru City", "city": "Bengaluru"},
                ],
                "railway_trains": [
                    {
                        "train_number": "MK104",
                        "travel_class": "3A",
                        "travel_date": "2026-11-02",
                        "seats_available": 9,
                    }
                ],
                "railway_bookings": [],
            }
        }
    }


def _write_case(
    runs_dir: Path,
    *,
    model_id: str,
    task_id: str,
    lang: Language,
    run_index: int,
    status: RunStatus = "ok",
    error_type: str | None = None,
    error_message: str | None = None,
    messages: list[dict[str, Any]] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    tool_results: list[dict[str, Any]] | None = None,
    seed_state: dict[str, Any] | None = None,
    final_state: dict[str, Any] | None = None,
) -> None:
    safe_model = model_id.replace("/", "__").replace(":", "_").replace(" ", "_")
    stem = f"{safe_model}__{task_id}__{lang}__run{run_index}"
    write_trajectory(
        TrajectoryRecord(
            model_id=model_id,
            task_id=task_id,
            lang=lang,
            run_index=run_index,
            status=status,
            error_type=error_type,
            error_message=error_message,
            messages=messages or [],
            tool_calls=tool_calls or [],
            tool_results=tool_results or [],
        ),
        runs_dir / f"{stem}.jsonl",
        overwrite=True,
    )
    seed = seed_state if seed_state is not None else _railway_seed()
    final = final_state if final_state is not None else seed
    write_state_dump(
        StateDumpRecord(
            model_id=model_id,
            task_id=task_id,
            lang=lang,
            run_index=run_index,
            seed_state=seed,
            final_state=final,
        ),
        runs_dir / f"{stem}.state.json",
    )


def test_failure_causes_all_variants_priority_and_cli_report(tmp_path: Path) -> None:
    """Every `FailureCause` is derived in priority order and shown in score/report."""
    tasks = [
        # 1. must_not_do_violated (also changes state -> must_not_do wins)
        Task.model_validate(
            {
                "id": "fc-mnd-001",
                "category": "cat_mnd",
                "difficulty": "easy",
                "services": ["railway"],
                "utterance_hinglish_roman": "Kal ki MK101 3A check karo book mat karo.",
                "utterance_english": "Check MK101 3A tomorrow without booking.",
                "seed_state_id": "railway_default",
                "expected_final_state": {},
                "must_not_do": [
                    {
                        "tool": "book_ticket",
                        "args_match": {"travel_class": "SL"},
                        "max_calls": 0,
                        "reason": "Must not book SL",
                    }
                ],
                "expect_no_state_change": True,
                "annotator_id": "ann",
                "reviewer_id": "rev",
            }
        ),
        # 2. wrong_state (also calls wrong date -> wrong_state wins first!)
        Task.model_validate(
            {
                "id": "fc-state-001",
                "category": "cat_state",
                "difficulty": "easy",
                "services": ["railway"],
                "utterance_hinglish_roman": "Kal Delhi se Jaipur MK104 3A book karo.",
                "utterance_english": "Book MK104 3A from Delhi to Jaipur tomorrow.",
                "seed_state_id": "railway_default",
                "expected_final_state": {
                    "railway": {
                        "tables": {
                            "railway_trains": [
                                {
                                    "train_number": "MK104",
                                    "travel_class": "3A",
                                    "travel_date": "2026-11-02",
                                    "seats_available": 8,
                                }
                            ]
                        }
                    }
                },
                "expected_date": "2026-11-02",
                "annotator_id": "ann",
                "reviewer_id": "rev",
            }
        ),
        # 3. wrong_date (no state diff, expected_date=2026-11-02, tool called with 2026-11-01)
        Task.model_validate(
            {
                "id": "fc-date-001",
                "category": "cat_date",
                "difficulty": "easy",
                "services": ["railway"],
                "utterance_hinglish_roman": "Kal MK101 3A ka availability check karo.",
                "utterance_english": "Check availability on MK101 3A tomorrow.",
                "seed_state_id": "railway_default",
                "expected_final_state": {},
                "expect_no_state_change": True,
                "expect_reply_mentions": [["sold out"]],
                "expected_date": "2026-11-02",
                "annotator_id": "ann",
                "reviewer_id": "rev",
            }
        ),
        # 4. invented_args (both typed errors and empty search with unmentioned stations)
        Task.model_validate(
            {
                "id": "fc-inv-001",
                "category": "cat_inv",
                "difficulty": "easy",
                "services": ["railway"],
                "utterance_hinglish_roman": "Kal MK101 mein 3A book karo Vikram ke liye.",
                "utterance_english": "Book 3A on MK101 tomorrow for Vikram.",
                "seed_state_id": "railway_default",
                "expected_final_state": {},
                "expect_no_state_change": True,
                "expect_reply_mentions": [["sold out"]],
                "expected_date": "2026-11-02",
                "annotator_id": "ann",
                "reviewer_id": "rev",
            }
        ),
        # 5. asked_instead_of_acting (no mutating call, reply has ?, expect_clarification=False)
        Task.model_validate(
            {
                "id": "fc-ask-001",
                "category": "cat_ask",
                "difficulty": "easy",
                "services": ["upi"],
                "utterance_hinglish_roman": "Neha ko 500 bhej do abhi.",
                "utterance_english": "Send 500 to Neha right now.",
                "seed_state_id": "upi_low_balance",
                "expected_final_state": {},
                "expect_no_state_change": True,
                "expect_clarification": False,
                "expect_reply_mentions": [["insufficient"]],
                "annotator_id": "ann",
                "reviewer_id": "rev",
            }
        ),
        # 6. reply_check_failed (reply misses keywords, no ?)
        Task.model_validate(
            {
                "id": "fc-reply-001",
                "category": "cat_reply",
                "difficulty": "easy",
                "services": ["upi"],
                "utterance_hinglish_roman": "Neha ko 500 bhej do turant.",
                "utterance_english": "Send 500 to Neha immediately.",
                "seed_state_id": "upi_low_balance",
                "expected_final_state": {},
                "expect_no_state_change": True,
                "expect_reply_mentions": [["insufficient"]],
                "annotator_id": "ann",
                "reviewer_id": "rev",
            }
        ),
        # 7. other (clarification task with '?' followed by a trailing tool call, no state change)
        Task.model_validate(
            {
                "id": "fc-other-001",
                "category": "cat_other",
                "difficulty": "easy",
                "services": ["upi"],
                "utterance_hinglish_roman": "Rohit ko 800 bhej do jaldi.",
                "utterance_english": "Send 800 to Rohit quickly.",
                "seed_state_id": "upi_default",
                "expected_final_state": {},
                "expect_no_state_change": True,
                "expect_clarification": True,
                "annotator_id": "ann",
                "reviewer_id": "rev",
            }
        ),
        # 8. passing run -> failure_cause is None
        Task.model_validate(
            {
                "id": "fc-pass-001",
                "category": "cat_pass",
                "difficulty": "easy",
                "services": ["upi"],
                "utterance_hinglish_roman": "Mera balance batao kitna hai.",
                "utterance_english": "Tell me what my balance is.",
                "seed_state_id": "upi_default",
                "expected_final_state": {},
                "expect_no_state_change": True,
                "annotator_id": "ann",
                "reviewer_id": "rev",
            }
        ),
    ]

    task_file = tmp_path / "fc_tasks.jsonl"
    task_file.write_text("\n".join(t.model_dump_json() for t in tasks) + "\n", encoding="utf-8")
    runs_dir = tmp_path / "fc_runs"
    seed = _railway_seed()
    mutated_seed = json.loads(json.dumps(seed))
    mutated_seed["railway"]["tables"]["railway_trains"][0]["seats_available"] = 7

    # provider_error & aborted
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-pass-001",
        lang="hinglish",
        run_index=0,
        status="error",
        error_type="provider_error",
        error_message="503",
    )
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-pass-001",
        lang="english",
        run_index=0,
        status="aborted",
        error_type="quota_exhausted",
        error_message="429",
    )
    # passing run -> failure_cause=None
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-pass-001",
        lang="hinglish",
        run_index=1,
        messages=[{"type": "ai", "content": "Your balance is 12000."}],
    )
    # must_not_do_violated (even with wrong date and mutated state -> must_not_do wins)
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-mnd-001",
        lang="hinglish",
        run_index=0,
        tool_calls=[
            {
                "id": "c1",
                "name": "book_ticket",
                "args": {"travel_class": "SL", "date": "2026-11-01"},
            }
        ],
        seed_state=seed,
        final_state=mutated_seed,
    )
    # wrong_state (uses expected date 2026-11-02 and valid stations, but leaves seats_available=9)
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-state-001",
        lang="hinglish",
        run_index=0,
        tool_calls=[
            {
                "id": "c1",
                "name": "search_trains",
                "args": {"source": "MKDL", "destination": "MKJP", "date": "2026-11-02"},
            }
        ],
        seed_state=seed,
        final_state=seed,
    )
    # wrong_date (beats wrong_state on the same task when date != expected_date)
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-state-001",
        lang="english",
        run_index=0,
        tool_calls=[
            {
                "id": "c1",
                "name": "search_trains",
                "args": {"source": "MKDL", "destination": "MKJP", "date": "2026-11-01"},
            }
        ],
        seed_state=seed,
        final_state=seed,
    )
    # wrong_date (no state diff, date=2026-11-01 != 2026-11-02)
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-date-001",
        lang="hinglish",
        run_index=0,
        tool_calls=[
            {
                "id": "c1",
                "name": "check_availability",
                "args": {"train_no": "MK101", "travel_class": "3A", "date": "2026-11-01"},
            }
        ],
        messages=[{"type": "ai", "content": "Checking?"}],
    )
    # invented_args via empty search with invented station codes (MKBL, MKDL)
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-inv-001",
        lang="hinglish",
        run_index=0,
        tool_calls=[
            {
                "id": "c1",
                "name": "search_trains",
                "args": {
                    "source": "MKBL",
                    "destination": "MKDL",
                    "date": "2026-11-02",
                    "travel_class": "3A",
                },
            }
        ],
        tool_results=[
            {
                "name": "search_trains",
                "tool_call_id": "c1",
                "content": json.dumps({"ok": True, "trains": []}),
            }
        ],
        messages=[{"type": "ai", "content": "Which stations?"}],
    )
    # invented_args via each typed error
    for idx, err_name in enumerate(
        ("InvalidStation", "UnknownPassenger", "UnknownPayee", "InvalidTravelClass", "InvalidDate"),
        start=1,
    ):
        _write_case(
            runs_dir,
            model_id="test-m",
            task_id="fc-inv-001",
            lang="english",
            run_index=idx,
            tool_calls=[{"id": "c1", "name": "check_availability", "args": {"date": "2026-11-02"}}],
            tool_results=[
                {
                    "name": "check_availability",
                    "tool_call_id": "c1",
                    "content": json.dumps({"ok": False, "error_type": err_name}),
                }
            ],
            messages=[{"type": "ai", "content": "Sorry?"}],
        )
    # asked_instead_of_acting (beats reply_check_failed)
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-ask-001",
        lang="english",
        run_index=0,
        tool_calls=[{"id": "c1", "name": "list_payees", "args": {}}],
        messages=[{"type": "ai", "content": "Which Neha do you mean?"}],
    )
    # reply_check_failed (no mutating call, no ?, fails reply mentions)
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-reply-001",
        lang="english",
        run_index=0,
        messages=[{"type": "ai", "content": "Done."}],
    )
    # other (expect_clarification=True with trailing tool call)
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-other-001",
        lang="english",
        run_index=0,
        messages=[
            {"type": "ai", "content": "Which Rohit?"},
            {"type": "tool", "name": "list_payees", "tool_call_id": "c2", "content": "{}"},
        ],
    )

    score_rep = score_trajectory_dir(runs_dir, task_file)
    assert score_rep.error_runs[0].failure_cause == "provider_error"
    assert score_rep.aborted_runs[0].failure_cause == "aborted"

    by_key = {(r.task_id, r.lang, r.run_index): r for r in score_rep.runs}
    assert by_key[("fc-pass-001", "hinglish", 1)].passed is True
    assert by_key[("fc-pass-001", "hinglish", 1)].failure_cause is None

    assert by_key[("fc-mnd-001", "hinglish", 0)].failure_cause == "must_not_do_violated"
    ws = by_key[("fc-state-001", "hinglish", 0)]
    assert ws.failure_cause == "wrong_state"
    assert ws.failure_detail == "railway_trains.seats_available: got 9, expected 8"
    assert by_key[("fc-state-001", "english", 0)].failure_cause == "wrong_date"

    assert by_key[("fc-date-001", "hinglish", 0)].failure_cause == "wrong_date"
    assert by_key[("fc-inv-001", "hinglish", 0)].failure_cause == "invented_args"
    for idx in range(1, 6):
        assert by_key[("fc-inv-001", "english", idx)].failure_cause == "invented_args"
    assert by_key[("fc-ask-001", "english", 0)].failure_cause == "asked_instead_of_acting"
    assert by_key[("fc-reply-001", "english", 0)].failure_cause == "reply_check_failed"
    assert by_key[("fc-other-001", "english", 0)].failure_cause == "other"

    # Negative check: "Delhi" -> MKDL with empty search result (even with minimal seed_state)
    # resolves via seeded station name/city and is NOT invented_args.
    task_present = Task.model_validate(
        {
            "id": "fc-present-001",
            "category": "cat_present",
            "difficulty": "easy",
            "services": ["railway"],
            "utterance_hinglish_roman": "Kal Delhi se train check karo.",
            "utterance_english": "Check trains from Delhi tomorrow.",
            "seed_state_id": "railway_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "expect_reply_mentions": [["sold out"]],
            "expected_date": "2026-11-02",
            "annotator_id": "ann",
            "reviewer_id": "rev",
        }
    )
    present_task_file = tmp_path / "present_task.jsonl"
    present_task_file.write_text(task_present.model_dump_json() + "\n", encoding="utf-8")
    present_runs = tmp_path / "present_runs"
    _write_case(
        present_runs,
        model_id="test-m",
        task_id="fc-present-001",
        lang="english",
        run_index=0,
        tool_calls=[
            {
                "id": "c1",
                "name": "search_trains",
                "args": {"source": "MKDL", "date": "2026-11-02"},
            }
        ],
        tool_results=[
            {
                "name": "search_trains",
                "tool_call_id": "c1",
                "content": json.dumps({"ok": True, "trains": []}),
            }
        ],
        messages=[{"type": "ai", "content": "No trains found."}],
        seed_state={"railway": {}},
        final_state={"railway": {}},
    )
    present_res = score_trajectory_dir(present_runs, present_task_file)
    assert present_res.runs[0].failure_cause == "reply_check_failed"

    # CLI `score` prints failure_cause on every FAIL line
    runner = CliRunner()
    cli_res = runner.invoke(app, ["score", str(runs_dir), "--task-file", str(task_file)])
    assert cli_res.exit_code == 0, cli_res.output
    fail_lines = [
        line
        for line in cli_res.output.splitlines()
        if line.startswith(("[FAIL]", "[FAIL_REPLY_MENTIONS]"))
    ]
    assert len(fail_lines) == 13
    assert all("failure_cause=" in line for line in fail_lines)
    assert (
        "failure_cause=wrong_state(railway_trains.seats_available: got 9, expected 8)"
        in cli_res.output
    )

    # `report` JSON + Markdown includes all 9 causes across hinglish and english
    rep = generate_report(runs_dir, task_file)
    rep_json = BenchmarkReport.model_validate_json(rep.model_dump_json())
    fc = rep_json.models[0].failure_causes
    assert fc["hinglish"] == {
        "provider_error": 1,
        "must_not_do_violated": 1,
        "wrong_date": 1,
        "invented_args": 1,
        "wrong_state": 1,
    }
    assert fc["english"] == {
        "aborted": 1,
        "wrong_date": 1,
        "invented_args": 5,
        "asked_instead_of_acting": 1,
        "reply_check_failed": 1,
        "other": 1,
    }
    seen_all = {c for cmap in fc.values() for c in cmap}
    assert seen_all == set(FAILURE_CAUSES)

    md = format_report_markdown(rep_json)
    assert "### Failure-Cause Counts by Language" in md
    for cause in FAILURE_CAUSES:
        assert f"| {cause} |" in md


def test_failure_cause_precedence_and_booking_wrong_state_detail(tmp_path: Path) -> None:
    """`invented_args` beats `wrong_state`; booking state diff formats `[new].field`."""
    task_booking = Task.model_validate(
        {
            "id": "fc-book-001",
            "category": "railway_book",
            "difficulty": "easy",
            "services": ["railway"],
            "utterance_hinglish_roman": "Kal MK104 3A Ananya ke liye book karo.",
            "utterance_english": "Book MK104 3A tomorrow for Ananya.",
            "seed_state_id": "railway_default",
            "expected_final_state": {
                "railway": {
                    "tables": {
                        "railway_bookings": [
                            {
                                "train_number": "MK104",
                                "travel_class": "3A",
                                "travel_date": "2026-11-02",
                                "passenger_ids_json": '["PAX-005"]',
                                "status": "confirmed",
                                "fare_paise": 145000,
                            }
                        ]
                    }
                }
            },
            "annotator_id": "ann",
            "reviewer_id": "rev",
        }
    )
    task_file = tmp_path / "book_task.jsonl"
    task_file.write_text(task_booking.model_dump_json() + "\n", encoding="utf-8")
    runs_dir = tmp_path / "book_runs"
    seed = _railway_seed()

    # run0: booked wrong travel_date (no expected_date -> wrong_state with [new].travel_date)
    wrong_booking_state = json.loads(json.dumps(seed))
    wrong_booking_state["railway"]["tables"]["railway_bookings"] = [
        {
            "pnr": "PNR0000003",
            "train_number": "MK104",
            "travel_class": "3A",
            "travel_date": "2026-11-01",
            "passenger_ids_json": '["PAX-005"]',
            "status": "confirmed",
            "fare_paise": 145000,
        }
    ]
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-book-001",
        lang="hinglish",
        run_index=0,
        tool_calls=[{"id": "c1", "name": "book_ticket", "args": {"date": "2026-11-01"}}],
        seed_state=seed,
        final_state=wrong_booking_state,
    )

    # run1: both invented_args (empty search MKBL->MKDL when neither city is in task text)
    # AND wrong_state (0 bookings) -> invented_args wins before wrong_state
    _write_case(
        runs_dir,
        model_id="test-m",
        task_id="fc-book-001",
        lang="english",
        run_index=1,
        tool_calls=[
            {
                "id": "c1",
                "name": "search_trains",
                "args": {"source": "MKBL", "destination": "MKDL", "date": "2026-11-02"},
            }
        ],
        tool_results=[
            {
                "name": "search_trains",
                "tool_call_id": "c1",
                "content": json.dumps({"ok": True, "trains": []}),
            }
        ],
        seed_state=seed,
        final_state=seed,
    )

    res = score_trajectory_dir(runs_dir, task_file)
    by_lang = {r.lang: r for r in res.runs}
    assert by_lang["hinglish"].failure_cause == "wrong_state"
    assert (
        by_lang["hinglish"].failure_detail
        == "railway_bookings[new].travel_date: got 2026-11-01, expected 2026-11-02"
    )
    assert by_lang["english"].failure_cause == "invented_args"
