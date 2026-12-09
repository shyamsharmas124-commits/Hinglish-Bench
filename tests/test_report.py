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
    assert "task pass rate (majority vote)" in md.lower()
    assert "significant" not in md.lower()
    assert "significant" not in rep.model_dump_json().lower()
    assert m.paired.per_run_hinglish_minus_english == 0.0
    assert m.paired.per_run_diff_ci_low == 0.0
    assert m.paired.per_run_diff_ci_high == 0.0
    # Single-run tasks: pass^1 is defined, pass^2 and pass^3 have n_tasks=0
    assert m.by_language["hinglish"].pass_pow_k[1].value == round(4 / 6, 4)
    assert m.by_language["hinglish"].pass_pow_k[1].n_tasks == 6
    assert m.by_language["hinglish"].pass_pow_k[2].value is None
    assert m.by_language["hinglish"].pass_pow_k[2].n_tasks == 0
    assert m.by_language["hinglish"].pass_pow_k[3].value is None
    assert m.by_language["hinglish"].pass_pow_k[3].n_tasks == 0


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
    assert m.by_language["hinglish"].task_pass_rate == 0.75
    # Per-run hinglish: (2+1+1+1)/(3+2+1+1) = 5/7
    assert m.by_language["hinglish"].n_passed_runs == 5
    assert m.by_language["hinglish"].n_ok_runs == 7
    assert m.by_language["hinglish"].per_run_pass_rate == round(5 / 7, 4)
    # pass^k for hinglish:
    # k=1 (4 eligible: 2/3, 1/2, 1/1, 1/1) -> (2/3 + 0.5 + 1 + 1)/4 = 19/24 = 0.7917
    assert m.by_language["hinglish"].pass_pow_k[1].n_tasks == 4
    assert m.by_language["hinglish"].pass_pow_k[1].value == round(19 / 24, 4)
    # k=2 (2 eligible: t-both-pass C(2,2)/C(3,2)=1/3, t-tie-hi C(1,2)/C(2,2)=0) -> 1/6 = 0.1667
    assert m.by_language["hinglish"].pass_pow_k[2].n_tasks == 2
    assert m.by_language["hinglish"].pass_pow_k[2].value == round(1 / 6, 4)
    # k=3 (1 eligible: t-both-pass C(2,3)/C(3,3)=0) -> 0.0
    assert m.by_language["hinglish"].pass_pow_k[3].n_tasks == 1
    assert m.by_language["hinglish"].pass_pow_k[3].value == 0.0

    # English ok tasks: t-both-pass (True), t-tie-hi (True), t-aborted-hi (True) -> 3/3
    assert m.by_language["english"].n_tasks == 3
    assert m.by_language["english"].n_passed == 3
    assert m.by_language["english"].task_pass_rate == 1.0

    # Paired tasks: ONLY t-both-pass and t-tie-hi have ok runs in both languages
    assert m.paired.n_paired == 2
    assert m.paired.both_pass == 1
    assert m.paired.english_only == 1
    assert m.paired.hinglish_only == 0
    assert m.paired.neither == 0
    # Paired per-run: hinglish=(2+1)/(3+2)=3/5=0.6, english=2/2=1.0 -> diff=-0.4
    assert m.paired.hinglish_ok_runs == 5
    assert m.paired.english_ok_runs == 2
    assert m.paired.per_run_hinglish_pass_rate == 0.6
    assert m.paired.per_run_english_pass_rate == 1.0
    assert m.paired.per_run_hinglish_minus_english == -0.4
    assert m.paired.per_run_hinglish_minus_english is not None
    assert m.paired.per_run_diff_ci_low is not None and m.paired.per_run_diff_ci_high is not None
    assert (
        m.paired.per_run_diff_ci_low
        <= m.paired.per_run_hinglish_minus_english
        <= m.paired.per_run_diff_ci_high
    )

    by_task_map = {row.task_id: row for row in m.by_task}
    assert by_task_map["t-both-pass"].hinglish.ok_passes == 2
    assert by_task_map["t-both-pass"].hinglish.ok_runs == 3
    assert by_task_map["t-both-pass"].hinglish.flipping is True
    assert by_task_map["t-both-pass"].flipping is True
    assert by_task_map["t-errored-en"].english.error_runs == 1
    assert by_task_map["t-errored-en"].english.ok_runs == 0
    assert by_task_map["t-errored-en"].english.majority_passed is None
    assert by_task_map["t-aborted-hi"].hinglish.aborted_runs == 1
    assert json.loads(rep.model_dump_json())["scipy_version"] == rep.scipy_version


def test_report_multi_run_unbiased_pass_pow_k_two_stage_ci_and_flipping_table(
    tmp_path: Path,
) -> None:
    """Verify multi-run per-run CI, unbiased pass^k (k=1..3), flipping tasks, and clustered diff."""
    tasks = [_make_task(f"mr-{i:03d}", category="cat_x") for i in range(4)]
    task_file = tmp_path / "mr_tasks.jsonl"
    task_file.write_text(
        "\n".join(t.model_dump_json() for t in tasks) + "\n",
        encoding="utf-8",
    )
    runs_dir = tmp_path / "mr_runs"

    # Hinglish (3 runs/task): [3/3, 2/3 (flip), 1/3 (flip), 0/3] -> 6/12 = 0.5 per-run, 2/4 maj
    # English  (3 runs/task): [3/3, 3/3,        3/3,        0/3] -> 9/12 = 0.75 per-run, 3/4 maj
    hi_patterns = [
        (True, True, True),
        (True, False, True),
        (False, True, False),
        (False, False, False),
    ]
    en_patterns = [
        (True, True, True),
        (True, True, True),
        (True, True, True),
        (False, False, False),
    ]
    for task, hi_seq, en_seq in zip(tasks, hi_patterns, en_patterns, strict=True):
        for r_idx, ok in enumerate(hi_seq):
            _write_synthetic_run(
                runs_dir,
                model_id="test-model",
                task_id=task.id,
                lang="hinglish",
                run_index=r_idx,
                passed=ok,
            )
        for r_idx, ok in enumerate(en_seq):
            _write_synthetic_run(
                runs_dir,
                model_id="test-model",
                task_id=task.id,
                lang="english",
                run_index=r_idx,
                passed=ok,
            )

    rep = generate_report(runs_dir, task_file)
    m = rep.models[0]

    hi = m.by_language["hinglish"]
    assert hi.n_tasks == 4
    assert hi.n_passed == 2
    assert hi.task_pass_rate == 0.5
    assert hi.n_passed_runs == 6
    assert hi.n_ok_runs == 12
    assert hi.per_run_pass_rate == 0.5
    assert hi.per_run_ci_low is not None and hi.per_run_ci_high is not None
    assert hi.per_run_ci_low <= 0.5 <= hi.per_run_ci_high
    assert hi.per_run_ci_low < hi.per_run_ci_high

    # Unbiased pass^k for Hinglish:
    # c=[3,2,1,0], n=3:
    # k=1: (1 + 2/3 + 1/3 + 0)/4 = 0.5
    # k=2: (1 + 1/3 + 0 + 0)/4 = 1/3 = 0.3333
    # k=3: (1 + 0 + 0 + 0)/4 = 0.25
    assert hi.pass_pow_k[1].value == 0.5
    assert hi.pass_pow_k[2].value == round(1 / 3, 4)
    assert hi.pass_pow_k[3].value == 0.25
    assert all(hi.pass_pow_k[k].n_tasks == 4 for k in (1, 2, 3))

    en = m.by_language["english"]
    assert en.per_run_pass_rate == 0.75
    assert all(en.pass_pow_k[k].value == 0.75 for k in (1, 2, 3))

    # Paired stats: majority diff = 2/4 - 3/4 = -0.25; per-run diff = 6/12 - 9/12 = -0.25
    assert m.paired.hinglish_minus_english == -0.25
    assert m.paired.per_run_hinglish_minus_english == -0.25
    assert m.paired.per_run_diff_ci_low is not None and m.paired.per_run_diff_ci_high is not None
    assert m.paired.per_run_diff_ci_low < -0.25 < m.paired.per_run_diff_ci_high
    assert m.failure_causes == {
        "hinglish": {"wrong_state": 6},
        "english": {"wrong_state": 3},
    }

    md = format_report_markdown(rep)
    assert "Task pass rate (majority vote)" in md
    assert "Per-Run Pass Rate" in md
    assert "pass^k by Language" in md
    assert "Paired Per-Run Difference (Task-Clustered Bootstrap CI)" in md
    assert "Per-Task Breakdown (Passes / ok Runs)" in md
    assert "### Failure-Cause Counts by Language" in md
    assert "| wrong_state | 6 | 3 | 9 |" in md
    assert "| mr-001 | cat_x | 2/3 | PASS | 3/3 | PASS | hinglish |" in md
    assert "| mr-002 | cat_x | 1/3 | FAIL | 3/3 | PASS | hinglish |" in md
    assert "significant" not in md.lower()


def test_per_run_bootstrap_single_task_multi_run_resamples_within_task(tmp_path: Path) -> None:
    """With 1 task and 3 runs (1/3), two-stage bootstrap still captures within-task variance."""
    task = _make_task("single-001", category="cat_x")
    task_file = tmp_path / "single_task.jsonl"
    task_file.write_text(task.model_dump_json() + "\n", encoding="utf-8")
    runs_dir = tmp_path / "single_runs"

    for r_idx, ok in enumerate((True, False, False)):
        _write_synthetic_run(
            runs_dir,
            model_id="test-model",
            task_id=task.id,
            lang="hinglish",
            run_index=r_idx,
            passed=ok,
        )
        _write_synthetic_run(
            runs_dir,
            model_id="test-model",
            task_id=task.id,
            lang="english",
            run_index=r_idx,
            passed=True,
        )

    rep = generate_report(runs_dir, task_file)
    hi = rep.models[0].by_language["hinglish"]
    assert hi.per_run_pass_rate == round(1 / 3, 4)
    assert hi.per_run_pass_rate is not None
    assert hi.per_run_ci_low is not None and hi.per_run_ci_high is not None
    # Within-task resampling yields 0/3..3/3 across 10,000 draws -> non-degenerate CI
    assert hi.per_run_ci_low < hi.per_run_pass_rate < hi.per_run_ci_high
    p = rep.models[0].paired
    assert p.per_run_diff_ci_low is not None and p.per_run_diff_ci_high is not None
    assert p.per_run_diff_ci_low < -0.5 < p.per_run_diff_ci_high
