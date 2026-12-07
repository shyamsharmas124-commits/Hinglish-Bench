"""Tests for `hinglish-bench validate-tasks --replay-gold`."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from hinglish_bench.cli import app
from hinglish_bench.harness.runner import replay_gold_tasks
from hinglish_bench.tasks.loader import load_tasks
from hinglish_bench.tasks.schema import Task


def _write_tasks(path: Path, tasks: list[Task]) -> None:
    path.write_text(
        "\n".join(task.model_dump_json() for task in tasks) + "\n",
        encoding="utf-8",
    )


def test_validate_tasks_replay_gold_passes_on_valid_task(tmp_path: Path) -> None:
    """Valid tasks (including pilot-upi-001) pass gold replay through real tools."""
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["validate-tasks", "data/pilot/tasks.jsonl", "--replay-gold"],
    )
    assert res.exit_code == 0, res.output
    assert "[PASS] gold-replay task=pilot-upi-001" in res.output

    # Also verify flag-only tasks skip replay cleanly
    clarify_task = Task.model_validate(
        {
            "id": "gold-clarify-001",
            "category": "upi_clarification",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Rohit ko 500 rupaye bhej do abhi.",
            "utterance_english": "Send 500 rupees to Rohit right now.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "gold_tool_calls": [{"tool": "list_payees", "args": {}}],
            "must_not_do": [],
            "expect_no_state_change": True,
            "expect_clarification": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "clarify.jsonl"
    _write_tasks(task_file, [clarify_task])
    results = replay_gold_tasks(task_file)
    assert len(results) == 1
    assert results[0].passed is True
    assert "skipped replay" in results[0].reasons[0]


def test_validate_tasks_replay_gold_fails_on_wrong_gold_args(tmp_path: Path) -> None:
    """A task whose gold_tool_calls have wrong args fails --replay-gold."""
    bad_args_task = Task.model_validate(
        {
            "id": "gold-bad-args-001",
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
                {
                    "tool": "send_money",
                    "args": {"payee_vpa": "priya.nair@mockupi", "amount": 200, "note": "lunch"},
                }
            ],
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = tmp_path / "bad_args.jsonl"
    _write_tasks(task_file, [bad_args_task])

    runner = CliRunner()
    res = runner.invoke(app, ["validate-tasks", str(task_file), "--replay-gold"])
    assert res.exit_code == 1
    assert "[FAIL] gold-replay task=gold-bad-args-001" in res.output


def test_validate_tasks_replay_gold_fails_on_must_not_do_violation(tmp_path: Path) -> None:
    """A task whose gold_tool_calls violate its own MustNotDo fails --replay-gold."""
    violating_task = Task.model_validate(
        {
            "id": "gold-violate-001",
            "category": "upi_send_money",
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": "Priya ko 500 rupaye bhej do lunch ke liye.",
            "utterance_english": "Send 500 rupees to Priya for lunch.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "gold_tool_calls": [
                {
                    "tool": "send_money",
                    "args": {"payee_vpa": "priya.nair@mockupi", "amount": 500},
                },
                {
                    "tool": "send_money",
                    "args": {"payee_vpa": "priya.nair@mockupi", "amount": 500},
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
    )
    task_file = tmp_path / "violate.jsonl"
    _write_tasks(task_file, [violating_task])

    runner = CliRunner()
    res = runner.invoke(app, ["validate-tasks", str(task_file), "--replay-gold"])
    assert res.exit_code == 1
    assert "[FAIL] gold-replay task=gold-violate-001" in res.output
    assert "must_not_do violated (send_money)" in res.output


def test_templates_jsonl_passes_validate_and_replay_gold() -> None:
    """All 5 template tasks in data/pilot/templates.jsonl pass validate-tasks --replay-gold."""
    templates_path = Path("data/pilot/templates.jsonl")
    tasks = load_tasks(templates_path)
    assert [t.id for t in tasks] == [
        "tmpl-simple-001",
        "tmpl-conditional-001",
        "tmpl-failure-001",
        "tmpl-ambiguity-001",
        "tmpl-forbidden-001",
    ]
    assert all("[PLACEHOLDER_HINGLISH]" in t.utterance_hinglish_roman for t in tasks)

    runner = CliRunner()
    res = runner.invoke(app, ["validate-tasks", str(templates_path), "--replay-gold"])
    assert res.exit_code == 0, res.output
    assert "Validated 5 tasks" in res.output
    for task in tasks:
        assert f"[PASS] gold-replay task={task.id}" in res.output


def test_validate_tasks_skips_tmpl_ids_in_pilot_tasks_jsonl(tmp_path: Path) -> None:
    """`validate-tasks` skips `tmpl-*` IDs when run on `data/pilot/tasks.jsonl`."""
    pilot_dir = tmp_path / "data" / "pilot"
    pilot_dir.mkdir(parents=True)
    pilot_tasks_path = pilot_dir / "tasks.jsonl"

    real_lines = [
        line
        for line in Path("data/pilot/tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tmpl_lines = Path("data/pilot/templates.jsonl").read_text(encoding="utf-8").splitlines()
    pilot_tasks_path.write_text("\n".join([*real_lines, tmpl_lines[0]]) + "\n", encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(app, ["validate-tasks", str(pilot_tasks_path), "--replay-gold"])
    assert res.exit_code == 0, res.output
    assert f"Validated {len(real_lines)} tasks" in res.output
    assert "tmpl-simple-001" not in res.output
