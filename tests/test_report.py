"""Tests for `hinglish-bench report` statistics, majority vote, paired McNemar, and formatting."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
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
from hinglish_bench.tasks.schema import Task


def _make_task(task_id: str, category: str = "upi_balance") -> Task:
    return Task.model_validate(
        {
            "id": task_id,
            "category": category,
            "difficulty": "easy",
            "services": ["upi"],
            "utterance_hinglish_roman": f"Mera balance check karo {task_id}.",
            "utterance_english": f"Check my wallet balance for {task_id}.",
            "seed_state_id": "upi_default",
            "expected_final_state": {},
            "expect_no_state_change": True,
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )


def _write_synthetic_run(
    runs_dir: Path,
    *,
    model_id: str,
    task_id: str,
    lang: Language,
    run_index: int,
    status: RunStatus = "ok",
    passed: bool = True,
    cost_usd: float | None = 0.001,
    cost_known: bool = True,
    cost_note: str | None = None,
    run_date: str = "2026-12-08T10:00:00+05:30",
    model_params: Mapping[str, Any] | None = None,
) -> None:
    safe_model = model_id.replace("/", "__").replace(":", "_").replace(" ", "_")
    stem = f"{safe_model}__{task_id}__{lang}__run{run_index}"
    write_trajectory(
        TrajectoryRecord(
            model_id=model_id,
            task_id=task_id,
            lang=lang,
            run_index=run_index,
            run_date=run_date,
            status=status,
            error_type="provider_error"
            if status == "error"
            else ("rate_limited" if status == "aborted" else None),
            error_message="boom" if status != "ok" else None,
            messages=[{"type": "ai", "content": "Balance is 12000."}],
            cost_usd=cost_usd,
            cost_known=cost_known,
            cost_note=cost_note,
            model_params=dict(model_params or {}),
        ),
        runs_dir / f"{stem}.jsonl",
        overwrite=True,
    )
    seed_state = {"upi": {"tables": {"upi_accounts": [{"balance_paise": 1_200_000}]}}}
    final_state = (
        seed_state
        if passed
        else {"upi": {"tables": {"upi_accounts": [{"balance_paise": 999_999}]}}}
    )
    write_state_dump(
        StateDumpRecord(
            model_id=model_id,
            task_id=task_id,
            lang=lang,
            run_index=run_index,
            seed_state=seed_state,
            final_state=final_state,
        ),
        runs_dir / f"{stem}.state.json",
    )


def test_report_all_equal_results_and_underpowered_warning(tmp_path: Path) -> None:
    """All-equal Hinglish & English outcomes yield diff=0, McNemar p=1.0, underpowered warning."""
    tasks = [_make_task(f"eq-{i:03d}", category="upi_balance") for i in range(6)]
    task_file = tmp_path / "eq_tasks.jsonl"
    task_file.write_text(
        "\n".join(t.model_dump_json() for t in tasks) + "\n",
        encoding="utf-8",
    )
    runs_dir = tmp_path / "eq_runs"
    params = {"chat_template_kwargs": {"enable_thinking": False}}

    for idx, task in enumerate(tasks):
        passed = idx < 4
        for lang in ("hinglish", "english"):
            _write_synthetic_run(
                runs_dir,
                model_id="nvidia:nvidia/nemotron-3.5-bolt-e4b",
                task_id=task.id,
                lang=lang,
                run_index=0,
                passed=passed,
                cost_usd=0.0,
                cost_known=False,
                cost_note="free tier credits",
                model_params=params,
            )

    rep = generate_report(runs_dir, task_file)
    assert rep.task_file_hash == hashlib.sha256(task_file.read_bytes()).hexdigest()
    assert len(rep.models) == 1
    m = rep.models[0]
    assert m.model_id == "nvidia:nvidia/nemotron-3.5-bolt-e4b"
    assert m.model_params == [params]
    assert "unknown" in m.cost_display
    assert m.paired.n_paired == 6
    assert m.paired.both_pass == 4
    assert m.paired.english_only == 0
    assert m.paired.hinglish_only == 0
    assert m.paired.neither == 2
    assert m.paired.hinglish_minus_english == 0.0
    assert m.paired.diff_ci_low == 0.0
    assert m.paired.diff_ci_high == 0.0
    assert m.paired.mcnemar_p_value == 1.0
    assert m.paired.underpowered is True
    assert m.paired.warning is not None and "underpowered" in m.paired.warning

    md = format_report_markdown(rep)
    assert "underpowered" in md.lower()
    assert "majority vote" in md.lower()
    assert "significant" not in md.lower()
    assert "significant" not in rep.model_dump_json().lower()


def test_report_clear_gap_cli_out_and_json_no_significant_wording(tmp_path: Path) -> None:
    """Clear Hinglish vs English gap (n=22 >= 20) computes exact McNemar & writes MD + JSON."""
    tasks = [
        _make_task(f"gap-{i:03d}", category="upi_send" if i % 2 == 0 else "upi_balance")
        for i in range(22)
    ]
    task_file = tmp_path / "gap_tasks.jsonl"
    task_file.write_text(
        "\n".join(t.model_dump_json() for t in tasks) + "\n",
        encoding="utf-8",
    )
    runs_dir = tmp_path / "gap_runs"

    for idx, task in enumerate(tasks):
        # 20 English pass, 5 Hinglish pass -> 15 discordant English-only, 0 Hinglish-only
        _write_synthetic_run(
            runs_dir,
            model_id="claude-haiku-5-5",
            task_id=task.id,
            lang="english",
            run_index=0,
            passed=idx < 20,
            cost_usd=0.0025,
            cost_known=True,
        )
        _write_synthetic_run(
            runs_dir,
            model_id="claude-haiku-5-5",
            task_id=task.id,
            lang="hinglish",
            run_index=0,
            passed=idx < 5,
            cost_usd=0.0025,
            cost_known=True,
        )

    out_md = tmp_path / "out" / "report.md"
    out_json = tmp_path / "out" / "report.json"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "report",
            str(runs_dir),
            "--task-file",
            str(task_file),
            "--out",
            str(out_md),
            "--json",
            str(out_json),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_md.exists()
    assert out_json.exists()

    md_text = out_md.read_text(encoding="utf-8")
    json_text = out_json.read_text(encoding="utf-8")
    assert "significant" not in md_text.lower()
    assert "significant" not in json_text.lower()
    assert "underpowered" not in md_text.lower()

    parsed = BenchmarkReport.model_validate_json(json_text)
    m = parsed.models[0]
    assert m.ok_count == 44
    assert m.error_count == 0
    assert m.aborted_count == 0
    assert m.cost_display == "$0.1100"
    assert m.paired.n_paired == 22
    assert m.paired.both_pass == 5
    assert m.paired.english_only == 15
    assert m.paired.hinglish_only == 0
    assert m.paired.neither == 2
    assert m.paired.underpowered is False
    assert m.paired.warning is None
    assert m.paired.hinglish_minus_english is not None and m.paired.hinglish_minus_english < -0.5
    assert m.paired.diff_ci_low is not None and m.paired.diff_ci_high is not None
    assert m.paired.diff_ci_high < 0.0
    # scipy.stats.binomtest(0, 15, 0.5).pvalue == 2 / 2**15 == 0.000061035...
    assert m.paired.mcnemar_p_value is not None and m.paired.mcnemar_p_value < 0.001
    assert {c.category for c in m.by_category} == {"upi_balance", "upi_send"}
    assert "Model: `claude-haiku-5-5`" in md_text
    assert parsed.task_file_hash in md_text
    assert parsed.git_commit in md_text


def test_report_excludes_missing_twins_errors_aborted_and_uses_majority_vote(
    tmp_path: Path,
) -> None:
    """Missing twins, error/aborted runs are excluded from paired table; ties fail majority vote."""
    tasks = [
        _make_task("t-both-pass", category="cat_a"),
        _make_task("t-tie-hi", category="cat_a"),
        _make_task("t-missing-en", category="cat_b"),
        _make_task("t-errored-en", category="cat_b"),
        _make_task("t-aborted-hi", category="cat_b"),
    ]
    task_file = tmp_path / "edge_tasks.jsonl"
    task_file.write_text(
        "\n".join(t.model_dump_json() for t in tasks) + "\n",
        encoding="utf-8",
    )
    runs_dir = tmp_path / "edge_runs"

    # t-both-pass: 3 hinglish runs (2 pass, 1 fail -> majority True); 1 english pass -> paired pass
    for idx, ok in enumerate((True, False, True)):
        _write_synthetic_run(
            runs_dir,
            model_id="gpt-4o-mini",
            task_id="t-both-pass",
            lang="hinglish",
            run_index=idx,
            passed=ok,
        )
    _write_synthetic_run(
        runs_dir,
        model_id="gpt-4o-mini",
        task_id="t-both-pass",
        lang="english",
        run_index=0,
        passed=True,
    )

    # t-tie-hi: 2 hinglish runs (1 pass, 1 fail -> tie = FAIL); 1 english pass -> english_only
    for idx, ok in enumerate((True, False)):
        _write_synthetic_run(
            runs_dir,
            model_id="gpt-4o-mini",
            task_id="t-tie-hi",
            lang="hinglish",
            run_index=idx,
            passed=ok,
        )
    _write_synthetic_run(
        runs_dir,
        model_id="gpt-4o-mini",
        task_id="t-tie-hi",
        lang="english",
        run_index=0,
        passed=True,
    )

    # t-missing-en: hinglish ok, english missing -> NOT in paired table
    _write_synthetic_run(
        runs_dir,
        model_id="gpt-4o-mini",
        task_id="t-missing-en",
        lang="hinglish",
        run_index=0,
        passed=True,
    )

    # t-errored-en: hinglish ok, english has only status='error' -> NOT in paired table
    _write_synthetic_run(
        runs_dir,
        model_id="gpt-4o-mini",
        task_id="t-errored-en",
        lang="hinglish",
        run_index=0,
        passed=True,
    )
    _write_synthetic_run(
        runs_dir,
        model_id="gpt-4o-mini",
        task_id="t-errored-en",
        lang="english",
        run_index=0,
        status="error",
        passed=False,
    )

    # t-aborted-hi: hinglish aborted, english ok -> NOT in paired table
    _write_synthetic_run(
        runs_dir,
        model_id="gpt-4o-mini",
        task_id="t-aborted-hi",
        lang="hinglish",
        run_index=0,
        status="aborted",
        passed=False,
    )
    _write_synthetic_run(
        runs_dir,
        model_id="gpt-4o-mini",
        task_id="t-aborted-hi",
        lang="english",
        run_index=0,
        passed=True,
    )

    rep = generate_report(runs_dir, task_file)
    m = rep.models[0]
    assert m.ok_count == 10
    assert m.error_count == 1
    assert m.aborted_count == 1
    assert m.total_runs == 12

    # Hinglish ok tasks: t-both-pass (T), t-tie-hi (F tie), t-missing-en (T), t-errored-en (T)
    assert m.by_language["hinglish"].n_tasks == 4
    assert m.by_language["hinglish"].n_passed == 3
    assert m.by_language["hinglish"].pass_at_1 == 0.75

    # English ok tasks: t-both-pass (True), t-tie-hi (True), t-aborted-hi (True) -> 3/3
    assert m.by_language["english"].n_tasks == 3
    assert m.by_language["english"].n_passed == 3
    assert m.by_language["english"].pass_at_1 == 1.0

    # Paired tasks: ONLY t-both-pass and t-tie-hi have ok runs in both languages
    assert m.paired.n_paired == 2
    assert m.paired.both_pass == 1
    assert m.paired.english_only == 1
    assert m.paired.hinglish_only == 0
    assert m.paired.neither == 0
    assert json.loads(rep.model_dump_json())["scipy_version"] == rep.scipy_version
