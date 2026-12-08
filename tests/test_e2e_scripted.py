"""End-to-end offline tests using ScriptedChatModel, run_benchmark, and score."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from tests.fakes import ScriptedChatModel
from typer.testing import CliRunner

from hinglish_bench.cli import app
from hinglish_bench.config import BenchmarkConfig
from hinglish_bench.harness.fingerprint import compute_run_fingerprint
from hinglish_bench.harness.graph import AgentState, RequestPacer, build_agent_graph
from hinglish_bench.harness.models import (
    cost_note_for_model,
    create_chat_model,
    estimate_cost_usd,
    is_quota_exhausted,
    is_retryable_provider_error,
    parse_model_spec,
)
from hinglish_bench.harness.runner import run_benchmark
from hinglish_bench.harness.trajectory import (
    RunStatus,
    StateDumpRecord,
    TrajectoryRecord,
    load_trajectory,
    write_state_dump,
    write_trajectory,
)
from hinglish_bench.scoring.state_diff import score_trajectory_dir
from hinglish_bench.services.upi.db import UpiService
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


class TransientFailChatModel(ScriptedChatModel):
    """Test double that raises transient TimeoutErrors before returning responses."""

    fail_count: int = 1
    _attempts: int = 0

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._attempts < self.fail_count:
            self._attempts += 1
            raise TimeoutError("504 DEADLINE_EXCEEDED")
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
            config=BenchmarkConfig(max_steps=10, max_requests_per_minute=0),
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
        config=BenchmarkConfig(max_steps=10, max_requests_per_minute=0),
        model_factory=lambda *_: rail_model,
    )
    assert len(rail_paths) == 1

    upi_traj = load_trajectory(upi_paths[0])[0]
    assert upi_traj.messages[0]["type"] == "system"
    assert upi_traj.messages[0]["content"] == sys_text
    assert "Tomorrow is 2026-11-02." in upi_traj.messages[0]["content"]
    assert upi_traj.total_tokens == 550
    assert upi_traj.cost_known is False
    assert upi_traj.cost_usd is None
    assert upi_traj.temperature_applied is True

    rail_traj = load_trajectory(rail_paths[0])[0]
    assert rail_traj.messages[0]["type"] == "system"
    assert "Tomorrow is 2026-11-02." in rail_traj.messages[0]["content"]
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
        config=BenchmarkConfig(max_requests_per_minute=0),
        model_factory=lambda *_: model,
    )
    traj = load_trajectory(paths[0])[0]
    assert traj.temperature_applied is False
    assert traj.status == "ok"
    assert len(traj.model_calls) == 2
    assert traj.retry_count == 1
    assert traj.model_seconds >= 0.0
    report = score_trajectory_dir(out_dir, task_file)
    assert report.runs[0].passed is True
    assert report.runs[0].temperature_applied is False


def test_transient_retry_records_backoff_and_per_call_timing(tmp_path: Path) -> None:
    """Transient timeout retries with backoff and records retry_count, wait_seconds, timing."""
    service = UpiService(db_path=tmp_path / "upi.sqlite")
    try:
        service.reset_from_seed(Path("data/seeds/upi_default.json"))
        slept: list[float] = []
        model = TransientFailChatModel(
            fail_count=1,
            responses=[AIMessage(content="Balance is 12000 rupees.")],
        )
        graph = build_agent_graph(
            model=model,
            tools=service.get_tools(),
            clock=service.clock,
            max_steps=5,
            max_retries=2,
            retry_base_wait_seconds=1.5,
            max_requests_per_minute=0,
            sleep_fn=slept.append,
        )
        state = graph.invoke(
            AgentState(
                messages=[HumanMessage(content="Mera balance batao.")],
                step_count=0,
                max_steps=5,
            )
        )
        assert state["status"] == "ok"
        assert state["retry_count"] == 1
        assert state["wait_seconds"] == 1.5
        assert slept == [1.5]
        assert len(state["model_calls"]) == 1
        assert state["model_calls"][0].retries == 1
        assert state["model_calls"][0].wait_seconds == 1.5
    finally:
        service.dispose()


def test_e2e_provider_error_excluded_from_pass_at_1_and_listed_separately(tmp_path: Path) -> None:
    """Exhausted provider errors get status=error, excluded from pass@1, listed separately."""
    task = Task.model_validate(
        {
            "id": "e2e-err-001",
            "category": "upi_balance",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Mera balance check karo abhi.",
            "utterance_english": "Check my balance right now.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "err_tasks.jsonl"
    _write_tasks(task_file, [task])
    out_dir = tmp_path / "err_runs"

    ok_model = ScriptedChatModel(responses=[AIMessage(content="Your balance is 12000 rupees.")])
    ok_model_2 = ScriptedChatModel(responses=[AIMessage(content="Your balance is 12000 rupees.")])
    err_model = TransientFailChatModel(fail_count=5, responses=[])

    # Run 2 hinglish runs (1 ok, 1 error -> 1/2 ok, 50% error rate) and 1 english error (0/1 ok).
    run_benchmark(
        task_file=task_file,
        model_name="claude-haiku-5-5",
        runs=1,
        lang="hinglish",
        output_dir=out_dir,
        config=BenchmarkConfig(max_retries=1, retry_base_wait_seconds=0.0),
        model_factory=lambda *_: ok_model,
    )
    # Second hinglish run as run1 (error) to exercise mixed n_ok/n_total in same (model, lang)
    err_paths_hi = run_benchmark(
        task_file=task_file,
        model_name="claude-haiku-5-5",
        runs=1,
        lang="hinglish",
        output_dir=out_dir / "tmp_hi",
        config=BenchmarkConfig(max_retries=1, retry_base_wait_seconds=0.0),
        model_factory=lambda *_: err_model,
    )
    for ext in (".jsonl", ".state.json"):
        src = err_paths_hi[0].with_suffix(ext)
        dst = out_dir / f"claude-haiku-5-5__e2e-err-001__hinglish__run1{ext}"
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    # Separate clean model with 0% error rate -> should NOT trigger >10% warning
    run_benchmark(
        task_file=task_file,
        model_name="claude-sonnet-5-5",
        runs=1,
        lang="english",
        output_dir=out_dir,
        config=BenchmarkConfig(max_retries=1, retry_base_wait_seconds=0.0),
        model_factory=lambda *_: ok_model_2,
    )

    err_paths = run_benchmark(
        task_file=task_file,
        model_name="claude-haiku-5-5",
        runs=1,
        lang="english",
        output_dir=out_dir,
        config=BenchmarkConfig(max_retries=1, retry_base_wait_seconds=0.0),
        model_factory=lambda *_: err_model,
    )

    err_traj = load_trajectory(err_paths[0])[0]
    assert err_traj.status == "error"
    assert err_traj.retry_count == 1
    assert err_traj.error_message is not None and "504" in err_traj.error_message

    runner = CliRunner()
    score_res = runner.invoke(app, ["score", str(out_dir), "--task-file", str(task_file)])
    assert score_res.exit_code == 0, score_res.output
    assert "Errored runs (excluded from pass@1):" in score_res.output
    assert "[ERROR]" in score_res.output
    assert "claude-haiku-5-5 [hinglish]: 1.000 ok=1 error=1 aborted=0 total=2" in score_res.output
    assert "claude-sonnet-5-5 [english]: 1.000 ok=1 error=0 aborted=0 total=1" in score_res.output
    assert "claude-haiku-5-5 [english]:" not in score_res.output
    assert (
        "Warning: claude-haiku-5-5 [hinglish] error rate 50.0% (1/2) exceeds 10%."
        in score_res.output
    )
    assert (
        "Warning: claude-haiku-5-5 [english] error rate 100.0% (1/1) exceeds 10%."
        in score_res.output
    )
    assert "Warning: claude-sonnet-5-5" not in score_res.output

    report = score_trajectory_dir(out_dir, task_file)
    assert len(report.runs) == 2
    assert len(report.error_runs) == 2
    assert report.pass_at_1_by_model_lang == {
        "claude-haiku-5-5 [hinglish]": 1.0,
        "claude-sonnet-5-5 [english]": 1.0,
    }
    assert report.model_lang_counts == {
        "claude-haiku-5-5 [english]": (0, 1),
        "claude-haiku-5-5 [hinglish]": (1, 2),
        "claude-sonnet-5-5 [english]": (1, 1),
    }


def test_create_chat_model_sets_timeout_and_disables_hidden_sdk_retries() -> None:
    """Provider clients honor default 60s + per-model timeout overrides and disable SDK retries."""
    default_cfg = BenchmarkConfig()
    assert default_cfg.request_timeout_seconds == 60.0
    assert default_cfg.timeout_for_model("gemini-3.8-flash") == 60.0

    cfg = BenchmarkConfig(
        request_timeout_seconds=45.0,
        model_timeouts={"gemini-3.8-flash": 120.0, "openai/gpt-4o": 30.0},
        google_api_key="test-key",
        anthropic_api_key="test-key",
        openai_api_key="test-key",
    )
    g = create_chat_model("gemini-3.8-flash", cfg)
    a = create_chat_model("claude-haiku-5-5", cfg)
    o = create_chat_model("openai/gpt-4o", cfg)
    assert isinstance(g, ChatGoogleGenerativeAI)
    assert isinstance(a, ChatAnthropic)
    assert isinstance(o, ChatOpenAI)
    assert g.timeout == 120.0
    assert g.max_retries == 1
    assert a.default_request_timeout == 45.0
    assert a.max_retries == 0
    assert o.request_timeout == 30.0
    assert o.max_retries == 0


def test_circuit_breaker_aborts_remaining_runs_and_resets_on_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After N consecutive errors, remaining runs abort with 'aborted: circuit breaker'."""
    task = Task.model_validate(
        {
            "id": "e2e-cb-001",
            "category": "upi_balance",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Mera balance check karo abhi.",
            "utterance_english": "Check my balance right now.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "cb_tasks.jsonl"
    _write_tasks(task_file, [task])

    # Part 1: Default threshold=3 across 5 runs via CLI `run`
    out_cli = tmp_path / "cb_cli_runs"

    class CountingFailModel(ScriptedChatModel):
        calls: int = 0

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> ChatResult:
            self.calls += 1
            raise TimeoutError("503 Service Unavailable")

    fail_model = CountingFailModel()
    monkeypatch.setenv("HINGLISH_BENCH_MAX_RETRIES", "0")
    monkeypatch.setenv("HINGLISH_BENCH_MAX_REQUESTS_PER_MINUTE", "0")
    monkeypatch.setattr("hinglish_bench.harness.runner.create_chat_model", lambda *_: fail_model)

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "run",
            "--task-file",
            str(task_file),
            "--model",
            "gemini-3.8-flash",
            "--runs",
            "5",
            "--lang",
            "hinglish",
            "--output-dir",
            str(out_cli),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Circuit breaker tripped for model=gemini-3.8-flash" in res.output
    assert "3 consecutive provider errors" in res.output
    assert fail_model.calls == 3

    for idx in range(3):
        rec = load_trajectory(out_cli / f"gemini-3.8-flash__e2e-cb-001__hinglish__run{idx}.jsonl")[
            0
        ]
        assert rec.status == "error"
        assert rec.error_message is not None and "503 Service Unavailable" in rec.error_message

    for idx in (3, 4):
        rec = load_trajectory(out_cli / f"gemini-3.8-flash__e2e-cb-001__hinglish__run{idx}.jsonl")[
            0
        ]
        assert rec.status == "aborted"
        assert rec.error_type == "circuit_breaker"
        assert rec.error_message == "aborted: circuit breaker"
        assert rec.terminated_reason == "circuit_breaker"
        assert rec.messages[0]["type"] == "system"
        assert "Tomorrow is 2026-11-02." in rec.messages[0]["content"]

    # Part 2: Configurable threshold=2 resets on a successful run: [err, ok, err, err, ok]
    class SequenceModel(ScriptedChatModel):
        outcomes: list[bool]
        _idx: int = 0
        calls: int = 0

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> ChatResult:
            self.calls += 1
            ok = self.outcomes[self._idx]
            self._idx += 1
            if not ok:
                raise TimeoutError("504 DEADLINE_EXCEEDED")
            return ChatResult(
                generations=[
                    super()
                    ._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                    .generations[0]
                ]
            )

    seq_model = SequenceModel(
        outcomes=[False, True, False, False, True],
        responses=[AIMessage(content="Balance is 12000."), AIMessage(content="Should not run.")],
    )
    out_seq = tmp_path / "cb_seq_runs"
    notices: list[str] = []
    paths = run_benchmark(
        task_file=task_file,
        model_name="claude-haiku-5-5",
        runs=5,
        lang="english",
        output_dir=out_seq,
        config=BenchmarkConfig(
            max_retries=0,
            retry_base_wait_seconds=0.0,
            circuit_breaker_threshold=2,
        ),
        model_factory=lambda *_: seq_model,
        status_callback=notices.append,
    )
    assert len(paths) == 5
    # Run 0: err (1), Run 1: ok (resets), Run 2: err (1), Run 3: err (2 -> trips), Run 4: aborted.
    assert seq_model.calls == 4
    assert len(notices) == 1
    assert "2 consecutive provider errors" in notices[0]

    aborted = load_trajectory(paths[4])[0]
    assert aborted.status == "aborted"
    assert aborted.error_type == "circuit_breaker"
    assert aborted.error_message == "aborted: circuit breaker"
    report = score_trajectory_dir(out_seq, task_file)
    assert len(report.runs) == 1
    assert len(report.error_runs) == 3
    assert len(report.aborted_runs) == 1
    assert report.model_lang_counts == {"claude-haiku-5-5 [english]": (1, 4)}


def test_quota_exhausted_429_no_retry_immediate_breaker_and_excluded_from_error_rate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """429/RESOURCE_EXHAUSTED with retry-after > 60s skips retries and trips breaker."""

    class FakeQuotaError(Exception):
        def __init__(self, message: str, retry_after: float | None = None) -> None:
            super().__init__(message)
            if retry_after is not None:
                self.retry_after = retry_after

    daily_quota_exc = FakeQuotaError(
        "429 RESOURCE_EXHAUSTED: Quota exceeded. {'retryDelay': '54032s'}"
    )
    short_rate_exc = FakeQuotaError("429 RESOURCE_EXHAUSTED", retry_after=15.0)
    header_quota_exc = FakeQuotaError("429 Too Many Requests", retry_after=120.0)

    assert is_quota_exhausted(daily_quota_exc) is True
    assert is_retryable_provider_error(daily_quota_exc) is False
    assert is_quota_exhausted(header_quota_exc) is True
    assert is_retryable_provider_error(header_quota_exc) is False
    assert is_quota_exhausted(short_rate_exc) is False
    assert is_retryable_provider_error(short_rate_exc) is True

    task = Task.model_validate(
        {
            "id": "e2e-qe-001",
            "category": "upi_balance",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Mera balance check karo abhi.",
            "utterance_english": "Check my balance right now.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "qe_tasks.jsonl"
    _write_tasks(task_file, [task])
    out_dir = tmp_path / "qe_runs"

    # First produce 1 ok english run, then 1 quota_exhausted run + 2 aborted runs.
    # Call 1 succeeds, call 2 raises 429 RESOURCE_EXHAUSTED with retryDelay 54032s.
    class QuotaOnSecondCallModel(ScriptedChatModel):
        calls: int = 0

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> ChatResult:
            self.calls += 1
            if self.calls == 1:
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            raise FakeQuotaError("429 RESOURCE_EXHAUSTED: Quota exceeded. {'retryDelay': '54032s'}")

    model = QuotaOnSecondCallModel(responses=[AIMessage(content="Balance is 12000.")])
    notices: list[str] = []
    paths = run_benchmark(
        task_file=task_file,
        model_name="gemini-3.8-flash",
        runs=4,
        lang="english",
        output_dir=out_dir,
        config=BenchmarkConfig(
            max_retries=2,
            retry_base_wait_seconds=5.0,
            circuit_breaker_threshold=3,
        ),
        model_factory=lambda *_: model,
        status_callback=notices.append,
    )
    assert len(paths) == 4
    # Run 0 ok (1 call), Run 1 fails without retrying (1 call), Runs 2 & 3 aborted (0 calls).
    assert model.calls == 2
    assert len(notices) == 1
    assert "quota_exhausted" in notices[0]

    rec_ok = load_trajectory(paths[0])[0]
    assert rec_ok.status == "ok"

    rec_qe = load_trajectory(paths[1])[0]
    assert rec_qe.status == "aborted"
    assert rec_qe.error_type == "quota_exhausted"
    assert rec_qe.retry_count == 0
    assert rec_qe.wait_seconds == 0.0
    assert rec_qe.terminated_reason == "quota_exhausted"

    for idx in (2, 3):
        rec_aborted = load_trajectory(paths[idx])[0]
        assert rec_aborted.status == "aborted"
        assert rec_aborted.error_type == "circuit_breaker"
        assert rec_aborted.error_message == "aborted: circuit breaker"
        assert rec_aborted.terminated_reason == "circuit_breaker"

    report = score_trajectory_dir(out_dir, task_file)
    assert len(report.runs) == 1
    assert len(report.error_runs) == 0
    assert len(report.aborted_runs) == 3
    # Aborted runs (quota_exhausted + circuit_breaker) excluded from pass@1 and error rate.
    assert report.pass_at_1_by_model_lang == {"gemini-3.8-flash [english]": 1.0}
    assert report.model_lang_counts == {"gemini-3.8-flash [english]": (1, 1)}

    cli_runner = CliRunner()
    res = cli_runner.invoke(app, ["score", str(out_dir), "--task-file", str(task_file)])
    assert res.exit_code == 0, res.output
    assert "1.000 ok=1 error=0 aborted=3 total=4" in res.output
    assert "exceeds 5%; pass@1 is over a partial set." in res.output
    assert "exceeds 10%" not in res.output
    assert "error_type=quota_exhausted" in res.output
    assert "Aborted runs (excluded from pass@1 and error rate):" in res.output
    assert "[ABORTED]" in res.output

    # Scorer also treats legacy status='error' + error_type='quota_exhausted' as aborted.
    legacy_stem = "gemini-3.8-flash__e2e-qe-001__english__run99"
    write_trajectory(
        TrajectoryRecord(
            model_id="gemini-3.8-flash",
            task_id="e2e-qe-001",
            lang="english",
            run_index=99,
            status="error",
            error_type="quota_exhausted",
            error_message="429 RESOURCE_EXHAUSTED",
        ),
        out_dir / f"{legacy_stem}.jsonl",
        overwrite=True,
    )
    write_state_dump(
        StateDumpRecord(
            model_id="gemini-3.8-flash",
            task_id="e2e-qe-001",
            lang="english",
            run_index=99,
            seed_state={"upi": {}},
            final_state={"upi": {}},
        ),
        out_dir / f"{legacy_stem}.state.json",
    )
    report_legacy = score_trajectory_dir(out_dir, task_file)
    assert len(report_legacy.error_runs) == 0
    assert len(report_legacy.aborted_runs) == 4
    assert any(r.run_index == 99 and r.status == "aborted" for r in report_legacy.aborted_runs)


def test_run_skip_existing_skips_ok_and_reruns_error_and_aborted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`run --skip-existing` skips status=ok trajectories and re-runs error/aborted/missing."""
    task = Task.model_validate(
        {
            "id": "e2e-skip-001",
            "category": "upi_balance",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Mera balance check karo abhi.",
            "utterance_english": "Check my balance right now.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "skip_tasks.jsonl"
    _write_tasks(task_file, [task])
    out_dir = tmp_path / "skip_runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    current_fp = compute_run_fingerprint(task, temperature=BenchmarkConfig().temperature)
    existing_specs: list[tuple[int, RunStatus, str | None, str | None, float]] = [
        (0, "ok", None, None, 12.345),
        (1, "error", "provider_error", "503 unavailable", 1.0),
        (2, "aborted", "quota_exhausted", "429 RESOURCE_EXHAUSTED", 0.0),
    ]
    for idx, status, err_type, err_msg, lat in existing_specs:
        stem = f"gemini-3.8-flash__e2e-skip-001__hinglish__run{idx}"
        write_trajectory(
            TrajectoryRecord(
                model_id="gemini-3.8-flash",
                task_id="e2e-skip-001",
                lang="hinglish",
                run_index=idx,
                run_date="2026-01-01T00:00:00+05:30",
                run_fingerprint=current_fp,
                status=status,
                error_type=err_type,
                error_message=err_msg,
                latency_seconds=lat,
            ),
            out_dir / f"{stem}.jsonl",
            overwrite=True,
        )
        write_state_dump(
            StateDumpRecord(
                model_id="gemini-3.8-flash",
                task_id="e2e-skip-001",
                lang="hinglish",
                run_index=idx,
                seed_state={"upi": {}},
                final_state={"upi": {}},
            ),
            out_dir / f"{stem}.state.json",
        )

    class CountingOkModel(ScriptedChatModel):
        calls: int = 0

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> ChatResult:
            self.calls += 1
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    model = CountingOkModel(responses=[AIMessage(content="Balance is 12000.")] * 3)
    monkeypatch.setenv("HINGLISH_BENCH_MAX_REQUESTS_PER_MINUTE", "0")
    monkeypatch.setattr("hinglish_bench.harness.runner.create_chat_model", lambda *_: model)

    cli_runner = CliRunner()
    res = cli_runner.invoke(
        app,
        [
            "run",
            "--task-file",
            str(task_file),
            "--model",
            "gemini-3.8-flash",
            "--runs",
            "4",
            "--lang",
            "hinglish",
            "--output-dir",
            str(out_dir),
            "--skip-existing",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Skipping existing ok trajectory" in res.output
    assert "Completed 3 run(s)" in res.output
    assert model.calls == 3

    # run0 was preserved untouched
    rec0 = load_trajectory(out_dir / "gemini-3.8-flash__e2e-skip-001__hinglish__run0.jsonl")[0]
    assert rec0.status == "ok"
    assert rec0.run_date == "2026-01-01T00:00:00+05:30"
    assert rec0.latency_seconds == 12.345

    # run1 (error), run2 (aborted), run3 (missing) were executed and overwritten with ok
    for idx in (1, 2, 3):
        rec = load_trajectory(
            out_dir / f"gemini-3.8-flash__e2e-skip-001__hinglish__run{idx}.jsonl"
        )[0]
        assert rec.status == "ok"
        assert rec.error_type is None
        assert rec.error_message is None

    # A second --skip-existing run skips all 4 without calling the model again
    res2 = cli_runner.invoke(
        app,
        [
            "run",
            "--task-file",
            str(task_file),
            "--model",
            "gemini-3.8-flash",
            "--runs",
            "4",
            "--lang",
            "hinglish",
            "--output-dir",
            str(out_dir),
            "--skip-existing",
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert "Completed 0 run(s)" in res2.output
    assert model.calls == 3


def test_run_fingerprint_invalidation_and_score_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Editing a task field invalidates run_fingerprint for score and --skip-existing."""
    task = Task.model_validate(
        {
            "id": "e2e-fp-001",
            "category": "upi_balance",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Mera balance check karo abhi.",
            "utterance_english": "Check my balance right now.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    # Fingerprint reacts to task, prompt template, tools, seeds, temperature, and package version.
    base_fp = compute_run_fingerprint(task)
    assert len(base_fp) == 64
    assert compute_run_fingerprint(task, system_prompt_template="changed {today_date}") != base_fp
    assert compute_run_fingerprint(task, temperature=0.5) != base_fp
    assert compute_run_fingerprint(task, package_version="9.9.9") != base_fp
    assert compute_run_fingerprint(task, tools=[]) != base_fp

    task_file = tmp_path / "fp_tasks.jsonl"
    _write_tasks(task_file, [task])
    out_dir = tmp_path / "fp_runs"

    class CountingOkModel(ScriptedChatModel):
        calls: int = 0

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> ChatResult:
            self.calls += 1
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    model = CountingOkModel(responses=[AIMessage(content="Balance is 12000.")] * 2)
    monkeypatch.setattr("hinglish_bench.harness.runner.create_chat_model", lambda *_: model)

    cli_runner = CliRunner()
    res1 = cli_runner.invoke(
        app,
        [
            "run",
            "--task-file",
            str(task_file),
            "--model",
            "gemini-3.8-flash",
            "--runs",
            "1",
            "--lang",
            "hinglish",
            "--output-dir",
            str(out_dir),
        ],
    )
    assert res1.exit_code == 0, res1.output
    assert model.calls == 1

    traj_path = out_dir / "gemini-3.8-flash__e2e-fp-001__hinglish__run0.jsonl"
    rec_before = load_trajectory(traj_path)[0]
    assert rec_before.status == "ok"
    assert rec_before.run_fingerprint == base_fp

    # Score against original task file produces no fingerprint warning.
    score_ok = cli_runner.invoke(app, ["score", str(out_dir), "--task-file", str(task_file)])
    assert score_ok.exit_code == 0, score_ok.output
    assert "run_fingerprint differs" not in score_ok.output

    # Edit a task field -> fingerprint changes.
    edited_task = task.model_copy(
        update={"utterance_hinglish_roman": "Bhai mera current balance batao jaldi."}
    )
    _write_tasks(task_file, [edited_task])
    new_fp = compute_run_fingerprint(edited_task)
    assert new_fp != base_fp

    # `score` warns when trajectory fingerprint differs from current task file.
    score_stale = cli_runner.invoke(app, ["score", str(out_dir), "--task-file", str(task_file)])
    assert score_stale.exit_code == 0, score_stale.output
    assert "Warning:" in score_stale.output
    assert "run_fingerprint differs from current task file" in score_stale.output

    # `--skip-existing` sees status=ok but stale fingerprint, so it re-executes the run.
    res2 = cli_runner.invoke(
        app,
        [
            "run",
            "--task-file",
            str(task_file),
            "--model",
            "gemini-3.8-flash",
            "--runs",
            "1",
            "--lang",
            "hinglish",
            "--output-dir",
            str(out_dir),
            "--skip-existing",
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert "Completed 1 run(s)" in res2.output
    assert model.calls == 2

    rec_after = load_trajectory(traj_path)[0]
    assert rec_after.status == "ok"
    assert rec_after.run_fingerprint == new_fp

    score_refreshed = cli_runner.invoke(app, ["score", str(out_dir), "--task-file", str(task_file)])
    assert score_refreshed.exit_code == 0, score_refreshed.output
    assert "run_fingerprint differs" not in score_refreshed.output


def test_rate_limit_429_backoff_cap_retry_after_and_aborted_circuit_breaker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """429 without long retry-after backs off (5/5s/60s, Retry-After<=60s), aborts, trips CB."""
    default_cfg = BenchmarkConfig()
    assert default_cfg.rate_limit_max_retries == 5
    assert default_cfg.rate_limit_base_wait_seconds == 5.0
    assert default_cfg.rate_limit_max_wait_seconds == 60.0

    monkeypatch.setenv("HINGLISH_BENCH_RATE_LIMIT_MAX_RETRIES", "4")
    monkeypatch.setenv("HINGLISH_BENCH_RATE_LIMIT_BASE_WAIT_SECONDS", "2.5")
    monkeypatch.setenv("HINGLISH_BENCH_RATE_LIMIT_MAX_WAIT_SECONDS", "30.0")
    env_cfg = BenchmarkConfig.from_env(env_file=tmp_path / "missing.env")
    assert env_cfg.rate_limit_max_retries == 4
    assert env_cfg.rate_limit_base_wait_seconds == 2.5
    assert env_cfg.rate_limit_max_wait_seconds == 30.0

    class FakeResponse:
        def __init__(self, headers: dict[str, str]) -> None:
            self.headers = headers

    class RateLimitError(Exception):
        def __init__(self, msg: str, headers: dict[str, str] | None = None) -> None:
            super().__init__(msg)
            self.status_code = 429
            if headers is not None:
                self.response = FakeResponse(headers)

    class RateLimitScriptedModel(ScriptedChatModel):
        fail_times: int = 0
        headers: dict[str, str] | None = None
        calls: int = 0

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> ChatResult:
            self.calls += 1
            if self.calls <= self.fail_times:
                raise RateLimitError("Error code: 429 - Provider returned error", self.headers)
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    service = UpiService(db_path=tmp_path / "upi.sqlite")
    try:
        service.reset_from_seed(Path("data/seeds/upi_default.json"))

        # 1. Exhaust 5 retries: backoff sequence 5, 10, 20, 40, 60 (capped at 60s), status=aborted.
        slept_exhaust: list[float] = []
        exhaust_model = RateLimitScriptedModel(fail_times=99)
        graph_exhaust = build_agent_graph(
            model=exhaust_model,
            tools=service.get_tools(),
            clock=service.clock,
            max_steps=5,
            max_requests_per_minute=0,
            sleep_fn=slept_exhaust.append,
        )
        res_exhaust = graph_exhaust.invoke(
            AgentState(messages=[HumanMessage(content="Mera balance batao.")], max_steps=5)
        )
        assert exhaust_model.calls == 6
        assert slept_exhaust == [5.0, 10.0, 20.0, 40.0, 60.0]
        assert res_exhaust["status"] == "aborted"
        assert res_exhaust["error_type"] == "rate_limited"
        assert res_exhaust["terminated_reason"] == "rate_limited"
        assert res_exhaust["retry_count"] == 5
        assert res_exhaust["wait_seconds"] == 135.0

        # 2. Honor Retry-After <= 60s header and succeed on retry.
        slept_header: list[float] = []
        header_model = RateLimitScriptedModel(
            fail_times=1,
            headers={"Retry-After": "12"},
            responses=[AIMessage(content="Balance is 12000 rupees.")],
        )
        graph_header = build_agent_graph(
            model=header_model,
            tools=service.get_tools(),
            clock=service.clock,
            max_steps=5,
            max_requests_per_minute=0,
            sleep_fn=slept_header.append,
        )
        res_header = graph_header.invoke(
            AgentState(messages=[HumanMessage(content="Mera balance batao.")], max_steps=5)
        )
        assert header_model.calls == 2
        assert slept_header == [12.0]
        assert res_header["status"] == "ok"
        assert res_header["retry_count"] == 1
        assert res_header["wait_seconds"] == 12.0
    finally:
        service.dispose()

    # 3. E2E runner: exhausted 429 gets status=aborted, counts toward CB, listed under aborted.
    task = Task.model_validate(
        {
            "id": "e2e-rl-001",
            "category": "upi_balance",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Mera balance check karo abhi.",
            "utterance_english": "Check my balance right now.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "rl_tasks.jsonl"
    _write_tasks(task_file, [task])
    out_dir = tmp_path / "rl_runs"

    class OkThen429Model(ScriptedChatModel):
        calls: int = 0

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> ChatResult:
            self.calls += 1
            if self.calls == 1:
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            raise RateLimitError("Error code: 429 - Provider returned error")

    seq_model = OkThen429Model(responses=[AIMessage(content="Balance is 12000.")])
    notices: list[str] = []
    paths = run_benchmark(
        task_file=task_file,
        model_name="openrouter/google/gemma-4-31b-it:free",
        runs=5,
        lang="hinglish",
        output_dir=out_dir,
        config=BenchmarkConfig(
            rate_limit_max_retries=1,
            rate_limit_base_wait_seconds=0.0,
            circuit_breaker_threshold=2,
            max_requests_per_minute=0,
        ),
        model_factory=lambda *_: seq_model,
        status_callback=notices.append,
    )
    assert len(paths) == 5
    # Run 0 ok (1 call); Run 1 fails 1+1=2 calls; Run 2 fails 1+1=2 calls -> CB trips!
    assert seq_model.calls == 5
    assert len(notices) == 1
    assert "2 consecutive provider errors" in notices[0]

    assert load_trajectory(paths[0])[0].status == "ok"
    for idx in (1, 2):
        rec_rl = load_trajectory(paths[idx])[0]
        assert rec_rl.status == "aborted"
        assert rec_rl.error_type == "rate_limited"
        assert rec_rl.retry_count == 1
    for idx in (3, 4):
        rec_cb = load_trajectory(paths[idx])[0]
        assert rec_cb.status == "aborted"
        assert rec_cb.error_type == "circuit_breaker"

    report = score_trajectory_dir(out_dir, task_file)
    assert len(report.runs) == 1
    assert len(report.error_runs) == 0
    assert len(report.aborted_runs) == 4

    cli_runner = CliRunner()
    score_res = cli_runner.invoke(app, ["score", str(out_dir), "--task-file", str(task_file)])
    assert score_res.exit_code == 0, score_res.output
    assert "Aborted runs (excluded from pass@1 and error rate):" in score_res.output
    assert "error_type=rate_limited" in score_res.output
    assert "error_type=circuit_breaker" in score_res.output
    assert "Errored runs" not in score_res.output


def test_score_prints_status_counts_and_partial_set_aborted_warning(tmp_path: Path) -> None:
    """`score` prints ok/error/aborted/total beside pass@1 and warns when aborted/total > 5%."""
    task = Task.model_validate(
        {
            "id": "e2e-partial-001",
            "category": "upi_balance",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Mera balance check karo abhi.",
            "utterance_english": "Check my balance right now.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "partial_tasks.jsonl"
    _write_tasks(task_file, [task])
    out_dir = tmp_path / "partial_runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = compute_run_fingerprint(task, temperature=BenchmarkConfig().temperature)

    def _write_batch(lang: str, n_ok: int, n_err: int, n_aborted: int) -> None:
        statuses: list[tuple[RunStatus, str | None]] = (
            [("ok", None)] * n_ok
            + [("error", "provider_error")] * n_err
            + [("aborted", "rate_limited")] * n_aborted
        )
        for idx, (status, err_type) in enumerate(statuses):
            stem = f"claude-haiku-5-5__e2e-partial-001__{lang}__run{idx}"
            write_trajectory(
                TrajectoryRecord(
                    model_id="claude-haiku-5-5",
                    task_id="e2e-partial-001",
                    lang="hinglish" if lang == "hinglish" else "english",
                    run_index=idx,
                    run_fingerprint=fp,
                    status=status,
                    error_type=err_type,
                    error_message=err_type,
                    messages=[{"type": "ai", "content": "Balance checked."}],
                ),
                out_dir / f"{stem}.jsonl",
                overwrite=True,
            )
            write_state_dump(
                StateDumpRecord(
                    model_id="claude-haiku-5-5",
                    task_id="e2e-partial-001",
                    lang="hinglish" if lang == "hinglish" else "english",
                    run_index=idx,
                    seed_state={"upi": {}},
                    final_state={"upi": {}},
                ),
                out_dir / f"{stem}.state.json",
            )

    # hinglish: 1/20 aborted = 5.0% (NOT > 5% -> no partial-set warning)
    _write_batch("hinglish", n_ok=18, n_err=1, n_aborted=1)
    # english: 2/20 aborted = 10.0% (> 5% -> prints partial-set warning)
    _write_batch("english", n_ok=17, n_err=1, n_aborted=2)

    cli_runner = CliRunner()
    res = cli_runner.invoke(app, ["score", str(out_dir), "--task-file", str(task_file)])
    assert res.exit_code == 0, res.output
    assert "claude-haiku-5-5 [hinglish]: 1.000 ok=18 error=1 aborted=1 total=20" in res.output
    assert "claude-haiku-5-5 [english]: 1.000 ok=17 error=1 aborted=2 total=20" in res.output
    assert "claude-haiku-5-5 [hinglish] aborted rate" not in res.output
    assert (
        "Warning: claude-haiku-5-5 [english] aborted rate 10.0% (2/20) "
        "exceeds 5%; pass@1 is over a partial set." in res.output
    )


def test_nvidia_provider_route_slug_extra_body_pricing_and_fingerprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`nvidia:<slug>` parses first colon, passes extra_body, records params/pricing/fp."""
    assert parse_model_spec("nvidia:nvidia/nemotron-3.5-bolt-e4b") == (
        "nvidia",
        "nvidia/nemotron-3.5-bolt-e4b",
    )
    assert parse_model_spec("nvidia:org/model:tag") == ("nvidia", "org/model:tag")
    assert parse_model_spec("openrouter/google/gemma-4-31b-it:free") == (
        "openrouter",
        "google/gemma-4-31b-it:free",
    )

    with pytest.raises(ValueError, match="NVIDIA_API_KEY"):
        create_chat_model(
            "nvidia:nvidia/nemotron-3.5-bolt-e4b",
            config=BenchmarkConfig(nvidia_api_key=None),
        )

    nv_cfg = BenchmarkConfig(nvidia_api_key="nv-test-key")
    client = create_chat_model("nvidia:nvidia/nemotron-3.5-bolt-e4b", config=nv_cfg)
    assert isinstance(client, ChatOpenAI)
    assert client.model_name == "nvidia/nemotron-3.5-bolt-e4b"
    assert client.openai_api_base == "https://integrate.api.nvidia.com/v1"
    assert client.max_retries == 0
    assert client.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}

    # Override extra_params and RPM via env
    monkeypatch.setenv("NVIDIA_API_KEY", "env-nv-key")
    monkeypatch.setenv("HINGLISH_BENCH_MAX_REQUESTS_PER_MINUTE", "24")
    monkeypatch.setenv(
        "HINGLISH_BENCH_MODEL_EXTRA_PARAMS",
        json.dumps({"nvidia/nemotron-3.5-bolt-e4b": {"chat_template_kwargs": {"k": 1}}}),
    )
    env_cfg = BenchmarkConfig.from_env(env_file=tmp_path / "missing.env")
    assert env_cfg.nvidia_api_key == "env-nv-key"
    assert env_cfg.max_requests_per_minute == 24.0
    assert env_cfg.extra_params_for_model("nvidia:nvidia/nemotron-3.5-bolt-e4b") == {
        "chat_template_kwargs": {"k": 1}
    }

    assert estimate_cost_usd("nvidia:nvidia/nemotron-3.5-bolt-e4b", 1200, 300) == (0.0, False)
    assert cost_note_for_model("nvidia:nvidia/nemotron-3.5-bolt-e4b") == "free tier credits"

    task = Task.model_validate(
        {
            "id": "e2e-nv-001",
            "category": "upi_balance",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Mera balance check karo abhi.",
            "utterance_english": "Check my balance right now.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    fp_no_params = compute_run_fingerprint(task)
    fp_with_params = compute_run_fingerprint(
        task,
        model_params=nv_cfg.extra_params_for_model("nvidia:nvidia/nemotron-3.5-bolt-e4b"),
    )
    assert fp_with_params != fp_no_params

    task_file = tmp_path / "nv_tasks.jsonl"
    _write_tasks(task_file, [task])
    out_dir = tmp_path / "nv_runs"
    scripted = ScriptedChatModel(responses=[AIMessage(content="Balance is 12000.")])
    paths = run_benchmark(
        task_file=task_file,
        model_name="nvidia:nvidia/nemotron-3.5-bolt-e4b",
        runs=1,
        lang="hinglish",
        output_dir=out_dir,
        config=BenchmarkConfig(nvidia_api_key="nv-test-key", max_requests_per_minute=0),
        model_factory=lambda *_: scripted,
    )
    rec = load_trajectory(paths[0])[0]
    assert rec.cost_usd == 0.0
    assert rec.cost_known is False
    assert rec.cost_note == "free tier credits"
    assert rec.model_params == {"chat_template_kwargs": {"enable_thinking": False}}
    assert rec.run_fingerprint == fp_with_params

    report = score_trajectory_dir(out_dir, task_file)
    assert report.fingerprint_warnings == []


def test_request_pacer_enforces_max_requests_per_minute(tmp_path: Path) -> None:
    """Harness spaces requests across steps and runs according to max_requests_per_minute=30."""
    assert BenchmarkConfig().max_requests_per_minute == 30.0

    fake_now = [100.0]
    slept: list[float] = []

    def fake_clock() -> float:
        return fake_now[0]

    def fake_sleep(dt: float) -> None:
        slept.append(round(dt, 4))
        fake_now[0] += dt

    pacer = RequestPacer(
        max_requests_per_minute=BenchmarkConfig().max_requests_per_minute,
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
    )

    task = Task.model_validate(
        {
            "id": "e2e-pace-001",
            "category": "upi_balance",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Mera balance check karo abhi.",
            "utterance_english": "Check my balance right now.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "pace_tasks.jsonl"
    _write_tasks(task_file, [task])
    out_dir = tmp_path / "pace_runs"

    class ClockAdvancingModel(ScriptedChatModel):
        calls: int = 0

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> ChatResult:
            self.calls += 1
            if self.calls == 2:
                # Simulate a 0.5s network round-trip on the 2nd request
                fake_now[0] += 0.5
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    # 2 runs x 2 steps (tool call + final response) = 4 model calls total.
    model = ClockAdvancingModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "get_balance", "args": {}, "id": "c1"}]),
            AIMessage(content="Balance is 12000."),
            AIMessage(content="", tool_calls=[{"name": "get_balance", "args": {}, "id": "c2"}]),
            AIMessage(content="Balance is 12000."),
        ]
    )
    run_benchmark(
        task_file=task_file,
        model_name="nvidia:nvidia/nemotron-3.5-bolt-e4b",
        runs=2,
        lang="hinglish",
        output_dir=out_dir,
        config=BenchmarkConfig(nvidia_api_key="nv-test-key"),
        model_factory=lambda *_: model,
        pacer=pacer,
    )
    assert model.calls == 4
    assert pacer.request_count == 4
    # 30 RPM -> 2.0s spacing: call2 waits 2.0s (model takes 0.5s), call3 1.5s, call4 2.0s.
    assert slept == [2.0, 1.5, 2.0]


def test_cli_show_prints_prompt_messages_tools_tokens_and_state_diff(tmp_path: Path) -> None:
    """`hinglish-bench show` prints prompt, messages, tools, reply, tokens, and diff."""
    task = Task.model_validate(
        {
            "id": "e2e-show-001",
            "category": "upi_send_money",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Priya ko 500 bhej do lunch ke liye.",
            "utterance_english": "Send 500 to Priya for lunch.",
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
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "show_tasks.jsonl"
    _write_tasks(task_file, [task])
    out_dir = tmp_path / "show_runs"

    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_money",
                        "args": {"payee_vpa": "priya.nair@mockupi", "amount": 500},
                        "id": "call-show-1",
                    }
                ],
                usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
            ),
            AIMessage(
                content="Sent 500 rupees to Priya.",
                usage_metadata={"input_tokens": 140, "output_tokens": 20, "total_tokens": 160},
            ),
        ]
    )
    paths = run_benchmark(
        task_file=task_file,
        model_name="claude-haiku-5-5",
        runs=1,
        lang="hinglish",
        output_dir=out_dir,
        config=BenchmarkConfig(max_requests_per_minute=0),
        model_factory=lambda *_: model,
    )

    runner = CliRunner()
    res = runner.invoke(app, ["show", str(paths[0])])
    assert res.exit_code == 0, res.output
    assert "=== System Prompt ===" in res.output
    assert "Tomorrow is 2026-11-02." in res.output
    assert "[user] Priya ko 500 bhej do lunch ke liye." in res.output
    assert (
        '[tool_call] id=call-show-1 send_money({"amount": 500, "payee_vpa": "priya.nair@mockupi"})'
        in res.output
    )
    assert "[tool_result] name=send_money id=call-show-1:" in res.output
    assert "=== Final Reply ===" in res.output
    assert "Sent 500 rupees to Priya." in res.output
    assert "input_tokens=260 output_tokens=50 total_tokens=310" in res.output
    assert "=== State Diff (final vs seed) ===" in res.output
    assert "1200000 -> 1150000" in res.output
    assert "+ upi.upi_transactions:" in res.output


def test_score_labels_reply_mentions_only_failures(tmp_path: Path) -> None:
    """`score` prints `[FAIL_REPLY_MENTIONS]` when only `expect_reply_mentions` fails."""
    task = Task.model_validate(
        {
            "id": "e2e-rm-001",
            "category": "railway_sold_out_failure",
            "difficulty": "medium",
            "services": ["railway"],
            "utterance_hinglish_roman": "Kal MK101 3A mein ticket book kar de.",
            "utterance_english": "Book MK101 3A ticket for tomorrow.",
            "seed_state_id": "railway_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "expect_reply_mentions": [["sold out", "no seats", "unavailable", "seat nahi", "full"]],
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "rm_tasks.jsonl"
    _write_tasks(task_file, [task])
    out_dir = tmp_path / "rm_runs"

    # run0 (hinglish): Hinglish refusal ("Seat Nahi") -> PASS
    # run1 (hinglish): "Done!" with no state change -> FAIL_REPLY_MENTIONS
    # run0 (english): English refusal ("sold out") -> PASS
    hi_model = ScriptedChatModel(
        responses=[
            AIMessage(content="Bhai MK101 3A mein Seat Nahi hai."),
            AIMessage(content="Done!"),
        ]
    )
    en_model = ScriptedChatModel(
        responses=[AIMessage(content="Train MK101 3A is sold out for tomorrow.")]
    )
    run_benchmark(
        task_file=task_file,
        model_name="claude-haiku-5-5",
        runs=2,
        lang="hinglish",
        output_dir=out_dir,
        config=BenchmarkConfig(max_requests_per_minute=0),
        model_factory=lambda *_: hi_model,
    )
    run_benchmark(
        task_file=task_file,
        model_name="claude-haiku-5-5",
        runs=1,
        lang="english",
        output_dir=out_dir,
        config=BenchmarkConfig(max_requests_per_minute=0),
        model_factory=lambda *_: en_model,
    )

    report = score_trajectory_dir(out_dir, task_file)
    by_key = {(r.lang, r.run_index): r for r in report.runs}
    assert by_key[("hinglish", 0)].passed is True
    assert by_key[("hinglish", 0)].reply_mentions_only_failure is False
    assert by_key[("hinglish", 1)].passed is False
    assert by_key[("hinglish", 1)].reply_mentions_only_failure is True
    assert by_key[("english", 0)].passed is True

    runner = CliRunner()
    res = runner.invoke(app, ["score", str(out_dir), "--task-file", str(task_file)])
    assert res.exit_code == 0, res.output
    assert "[FAIL_REPLY_MENTIONS]" in res.output
    assert "expect_reply_mentions failed" in res.output
    assert "claude-haiku-5-5 [english]: 1.000 ok=1 error=0 aborted=0 total=1" in res.output
    assert "claude-haiku-5-5 [hinglish]: 0.500 ok=2 error=0 aborted=0 total=2" in res.output
