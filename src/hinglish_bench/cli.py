"""Typer CLI for running, scoring, and validating hinglish-bench tasks."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from hinglish_bench.config import BenchmarkConfig
from hinglish_bench.harness.runner import replay_gold_tasks, run_benchmark
from hinglish_bench.harness.trajectory import Language
from hinglish_bench.scoring.state_diff import score_trajectory_dir
from hinglish_bench.tasks.loader import validate_tasks_file

app = typer.Typer(name="hinglish-bench", help="Hinglish agent benchmark CLI.")


class LangChoice(StrEnum):
    """Supported prompt language modes for benchmark evaluation."""

    hinglish = "hinglish"
    english = "english"


@app.command()
def run(
    model: Annotated[
        str, typer.Option(help="Model identifier (e.g. claude-haiku-5-5 or openai/gpt-4o-mini).")
    ],
    task_file: Annotated[
        Path, typer.Option("--task-file", help="Path to the JSONL task dataset.")
    ] = Path("data/pilot/tasks.jsonl"),
    runs: Annotated[int, typer.Option("--runs", min=1, help="Number of runs per task.")] = 1,
    lang: Annotated[
        LangChoice, typer.Option("--lang", help="Utterance language: hinglish or english.")
    ] = LangChoice.hinglish,
    output_dir: Annotated[
        Path, typer.Option("--output-dir", help="Directory for JSONL trajectory outputs.")
    ] = Path("runs"),
    seeds_dir: Annotated[
        Path, typer.Option("--seeds-dir", help="Directory containing seed JSON files.")
    ] = Path("data/seeds"),
    budget_cap_usd: Annotated[
        float | None, typer.Option("--budget-cap-usd", help="Override per-run budget cap in USD.")
    ] = None,
) -> None:
    """Execute tasks against reset mock services and write trajectory + state files."""
    config = BenchmarkConfig.from_env()
    if budget_cap_usd is not None:
        config = config.model_copy(update={"budget_cap_usd": budget_cap_usd})

    lang_literal: Language = "hinglish" if lang is LangChoice.hinglish else "english"
    try:
        written = run_benchmark(
            task_file=task_file,
            model_name=model,
            runs=runs,
            lang=lang_literal,
            output_dir=output_dir,
            seeds_dir=seeds_dir,
            config=config,
        )
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"Run failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    for path in written:
        typer.echo(f"Wrote {path}")
    typer.echo(f"Completed {len(written)} run(s) for model={model} lang={lang.value}.")


@app.command()
def score(
    trajectories_dir: Annotated[
        Path, typer.Argument(help="Directory containing trajectory JSONL and state dump files.")
    ] = Path("runs"),
    task_file: Annotated[
        Path, typer.Option("--task-file", help="Path to the JSONL task dataset.")
    ] = Path("data/pilot/tasks.jsonl"),
) -> None:
    """Score recorded trajectories and print per-task outcomes and aggregate pass@1."""
    try:
        report = score_trajectory_dir(trajectories_dir, task_file)
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"Score failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    for item in report.runs:
        status = "PASS" if item.passed else "FAIL"
        reason_text = "; ".join(item.reasons) if item.reasons else "ok"
        flags: list[str] = []
        if not item.cost_known:
            flags.append("cost_known=false")
        if not item.temperature_applied:
            flags.append("temperature_applied=false")
        flag_suffix = f" [{' '.join(flags)}]" if flags else ""
        typer.echo(
            f"[{status}]{flag_suffix} model={item.model_id} lang={item.lang} "
            f"task={item.task_id} run={item.run_index} | {reason_text}"
        )

    unknown_cost_count = sum(1 for item in report.runs if not item.cost_known)
    if unknown_cost_count:
        typer.echo(
            f"Warning: {unknown_cost_count} run(s) had unknown pricing (cost_known=false).",
            err=True,
        )

    typer.echo("\nAggregate pass@1:")
    for label, value in report.pass_at_1_by_model_lang.items():
        typer.echo(f"  {label}: {value:.3f}")


@app.command(name="validate-tasks")
def validate_tasks(
    tasks_file: Annotated[
        Path, typer.Argument(help="Path to the JSONL task file to validate.")
    ] = Path("data/pilot/tasks.jsonl"),
    replay_gold: Annotated[
        bool,
        typer.Option(
            "--replay-gold",
            help="Replay gold_tool_calls through real tools and score against expectations.",
        ),
    ] = False,
    seeds_dir: Annotated[
        Path, typer.Option("--seeds-dir", help="Directory containing seed JSON files.")
    ] = Path("data/seeds"),
) -> None:
    """Validate a JSONL task dataset against the Pydantic Task schema (and optionally gold)."""
    valid_count, errors = validate_tasks_file(tasks_file)
    if errors:
        for err in errors:
            typer.echo(err, err=True)
        raise typer.Exit(code=1)
    typer.echo(f"Validated {valid_count} tasks in {tasks_file}.")

    if replay_gold:
        replay_results = replay_gold_tasks(tasks_file, seeds_dir=seeds_dir)
        failed = False
        for res in replay_results:
            status = "PASS" if res.passed else "FAIL"
            reason_text = "; ".join(res.reasons) if res.reasons else "ok"
            typer.echo(f"[{status}] gold-replay task={res.task_id} | {reason_text}")
            if not res.passed:
                failed = True
        if failed:
            raise typer.Exit(code=1)
