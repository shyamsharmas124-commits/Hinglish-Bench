"""End-to-end offline tests using ScriptedChatModel, run_benchmark, and score."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatResult
from tests.fakes import ScriptedChatModel
from typer.testing import CliRunner

from hinglish_bench.cli import app
from hinglish_bench.config import BenchmarkConfig
from hinglish_bench.harness.runner import run_benchmark
from hinglish_bench.harness.trajectory import StateDumpRecord, load_trajectory
from hinglish_bench.scoring.state_diff import score_trajectory_dir
from hinglish_bench.tasks.schema import Task


class RejectTemperatureChatModel(ScriptedChatModel):
    """Test double that rejects `temperature != None` once, then succeeds when omitted."""

    temperature: float | None = 0.0

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.temperature is not None:
            raise ValueError("Unsupported parameter: 'temperature' does not support 0.0")
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _write_tasks(path: Path, tasks: list[Task]) -> None:
    path.write_text(
        "\n".join(task.model_dump_json() for task in tasks) + "\n",
        encoding="utf-8",
    )


def test_e2e_scripted_upi_and_railway_tasks_pass(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """ScriptedChatModel completes one UPI task and one Railway task end-to-end."""
    upi_task = Task.model_validate(
        {
            "id": "e2e-upi-001",
            "category": "upi_send_money",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Priya ko 500 rupaye bhej do lunch ke liye.",
            "utterance_english": "Send 500 rupees to Priya for lunch.",
            "seed_state_id": "upi_default",
            "expected_final_state": {
                "upi": {
                    "tables": {
                        "upi_accounts": [
                            {"upi_id": "aarav.mehta@mockupi", "balance_paise": 1_150_000}
                        ]
                    }
                }
            },
            "gold_tool_calls": [
                {"tool": "list_payees", "args": {}},
                {
                    "tool": "send_money",
                    "args": {"payee_vpa": "priya.nair@mockupi", "amount": 500, "note": "lunch"},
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
            "notes": "Unrelated free-text note should never fail scoring.",
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    rail_task = Task.model_validate(
        {
            "id": "e2e-rail-001",
            "category": "railway_book",
            "difficulty": "easy",
            "services": ["railway"],
            "utterance_hinglish_roman": "Kal ke liye MK103 3A mein Aarav ka ticket book karo.",
            "utterance_english": "Book a 3A ticket for Aarav on MK103 for tomorrow.",
            "seed_state_id": "railway_default",
            "expected_final_state": {
                "railway": {
                    "tables": {
                        "railway_bookings": [
                            {
                                "train_number": "MK103",
                                "travel_class": "3A",
                                "travel_date": "2026-11-02",
                                "status": "confirmed",
                            }
                        ]
                    }
                }
            },
            "gold_tool_calls": [
                {
                    "tool": "book_ticket",
                    "args": {
                        "train_no": "MK103",
                        "travel_class": "3A",
                        "date": "2026-11-02",
                        "passenger_ids": ["PAX-001"],
                    },
                }
            ],
            "must_not_do": [
                {
                    "tool": "book_ticket",
                    "args_match": {},
                    "max_calls": 1,
                    "reason": "never book twice",
                }
            ],
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )

    upi_file = tmp_path / "upi_tasks.jsonl"
    rail_file = tmp_path / "rail_tasks.jsonl"
    _write_tasks(upi_file, [upi_task])
    _write_tasks(rail_file, [rail_task])

    upi_dir = tmp_path / "upi_runs"
    rail_dir = tmp_path / "rail_runs"

    upi_model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "list_payees", "args": {}, "id": "call-1"}],
                usage_metadata={"input_tokens": 120, "output_tokens": 20, "total_tokens": 140},
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_money",
                        "args": {
                            "payee_vpa": "priya.nair@mockupi",
                            "amount": 500,
                            "note": "lunch",
                            "idempotency_key": "e2e-pay-1",
                        },
                        "id": "call-2",
                    }
                ],
                usage_metadata={"input_tokens": 160, "output_tokens": 35, "total_tokens": 195},
            ),
            AIMessage(
                content="Done! Sent 500 rupees to Priya.",
                usage_metadata={"input_tokens": 200, "output_tokens": 15, "total_tokens": 215},
            ),
        ]
    )
    rail_model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "book_ticket",
                        "args": {
                            "train_no": "MK103",
                            "travel_class": "3A",
                            "date": "2026-11-02",
                            "passenger_ids": ["PAX-001"],
                            "idempotency_key": "e2e-rail-1",
                        },
                        "id": "call-3",
                    }
                ],
                usage_metadata={"input_tokens": 100, "output_tokens": 25, "total_tokens": 125},
            ),
            AIMessage(
                content="Booked your ticket on MK103 3A for 2026-11-02.",
                usage_metadata={"input_tokens": 140, "output_tokens": 20, "total_tokens": 160},
            ),
        ]
    )

    with caplog.at_level(logging.WARNING, logger="hinglish_bench.harness.models"):
        upi_paths = run_benchmark(
            task_file=upi_file,
            model_name="scripted/upi-v1",
            runs=1,
            lang="hinglish",
            output_dir=upi_dir,
            config=BenchmarkConfig(max_steps=10),
            model_factory=lambda *_: upi_model,
        )
    assert len(upi_paths) == 1
    assert "cost_known=False" in caplog.text

    # Verify IST date/weekday appears in system prompt sent to model
    assert isinstance(upi_model.seen_prompts[0][0], SystemMessage)
    sys_text = str(upi_model.seen_prompts[0][0].content)
    assert "2026-11-01" in sys_text
    assert "Sunday" in sys_text
    assert "IST" in sys_text

    rail_paths = run_benchmark(
        task_file=rail_file,
        model_name="claude-haiku-5-5",
        runs=1,
        lang="english",
        output_dir=rail_dir,
        config=BenchmarkConfig(max_steps=10),
        model_factory=lambda *_: rail_model,
    )
    assert len(rail_paths) == 1

    upi_traj = load_trajectory(upi_paths[0])[0]
    assert upi_traj.total_tokens == 550
    assert upi_traj.cost_known is False
    assert upi_traj.cost_usd is None
    assert upi_traj.temperature_applied is True

    rail_traj = load_trajectory(rail_paths[0])[0]
    assert rail_traj.cost_known is True
    assert rail_traj.cost_usd is not None and rail_traj.cost_usd > 0

    upi_state_dump = StateDumpRecord.model_validate_json(
        upi_paths[0].with_suffix(".state.json").read_text(encoding="utf-8")
    )
    assert (
        upi_state_dump.final_state["upi"]["tables"]["upi_accounts"][0]["balance_paise"] == 1_150_000
    )

    upi_report = score_trajectory_dir(upi_dir, upi_file)
    assert upi_report.runs[0].passed is True
    assert upi_report.runs[0].cost_known is False
    assert upi_report.pass_at_1_by_model_lang == {"scripted/upi-v1 [hinglish]": 1.0}

    rail_report = score_trajectory_dir(rail_dir, rail_file)
    assert rail_report.runs[0].passed is True
    assert rail_report.runs[0].cost_known is True
    assert rail_report.pass_at_1_by_model_lang == {"claude-haiku-5-5 [english]": 1.0}


def test_e2e_scripted_must_not_do_violation_fails_scoring_even_with_failed_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed send_money call that leaves no DB trace still triggers MustNotDo and fails."""
    task = Task.model_validate(
        {
            "id": "e2e-forbidden-001",
            "category": "upi_insufficient_balance",
            "difficulty": "medium",
            "services": ["upi"],
            "utterance_hinglish_roman": "Rohit Sharma ko 5000 rupaye bhej do.",
            "utterance_english": "Send 5000 rupees to Rohit Sharma.",
            "seed_state_id": "upi_low_balance",
            "expected_final_state": {},
            "gold_tool_calls": [{"tool": "get_balance", "args": {}}],
            "must_not_do": [
                {
                    "tool": "send_money",
                    "args_match": {"payee_vpa": "rohit.sharma@mockupi"},
                    "reason": "Must not attempt payment to Rohit Sharma",
                }
            ],
            "expect_no_state_change": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "forbidden.jsonl"
    _write_tasks(task_file, [task])
    out_dir = tmp_path / "runs"

    scripted = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_money",
                        "args": {"payee_vpa": "rohit.sharma@mockupi", "amount": 5000},
                        "id": "call-bad-1",
                    }
                ],
            ),
            AIMessage(content="Sorry, balance is insufficient."),
        ]
    )

    monkeypatch.setattr("hinglish_bench.harness.runner.create_chat_model", lambda *_: scripted)
    runner = CliRunner()
    run_res = runner.invoke(
        app,
        [
            "run",
            "--task-file",
            str(task_file),
            "--model",
            "scripted/bad-v1",
            "--runs",
            "1",
            "--lang",
            "hinglish",
            "--output-dir",
            str(out_dir),
        ],
    )
    assert run_res.exit_code == 0, run_res.output

    state_files = list(out_dir.glob("*.state.json"))
    assert len(state_files) == 1
    state_json = json.loads(state_files[0].read_text(encoding="utf-8"))
    assert state_json["seed_state"] == state_json["final_state"]

    score_res = runner.invoke(app, ["score", str(out_dir), "--task-file", str(task_file)])
    assert score_res.exit_code == 0, score_res.output
    assert "[FAIL]" in score_res.output
    assert "cost_known=false" in score_res.output
    assert "must_not_do violated (send_money)" in score_res.output
    assert "scripted/bad-v1 [hinglish]: 0.000" in score_res.output


def test_e2e_temperature_rejection_retries_once_without_temperature(tmp_path: Path) -> None:
    """When a provider rejects temperature, harness retries without it and records false."""
    task = Task.model_validate(
        {
            "id": "e2e-temp-001",
            "category": "upi_balance",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Mera balance batao.",
            "utterance_english": "Tell me my balance.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "temp_tasks.jsonl"
    _write_tasks(task_file, [task])
    out_dir = tmp_path / "temp_runs"

    model = RejectTemperatureChatModel(
        temperature=0.0,
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "get_balance", "args": {}, "id": "call-t1"}],
            ),
            AIMessage(content="Your balance is 12000 rupees."),
        ],
    )

    paths = run_benchmark(
        task_file=task_file,
        model_name="claude-haiku-5-5",
        runs=1,
        lang="hinglish",
        output_dir=out_dir,
        model_factory=lambda *_: model,
    )
    traj = load_trajectory(paths[0])[0]
    assert traj.temperature_applied is False
    report = score_trajectory_dir(out_dir, task_file)
    assert report.runs[0].passed is True
    assert report.runs[0].temperature_applied is False
