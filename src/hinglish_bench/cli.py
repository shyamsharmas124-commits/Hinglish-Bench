"""Typer CLI for running, scoring, and validating hinglish-bench tasks."""

from __future__ import annotations

import json
import sys
import threading
import webbrowser
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from hinglish_bench.config import BenchmarkConfig
from hinglish_bench.harness.runner import (
    _public_run_config,
    replay_gold_tasks,
    run_benchmark,
)
from hinglish_bench.harness.trajectory import Language, StateDumpRecord, load_trajectory
from hinglish_bench.scoring.report import format_report_markdown, generate_report
from hinglish_bench.scoring.state_diff import (
    _extract_text,
    score_trajectory_dir,
    summarize_state_diff,
)
from hinglish_bench.tasks.loader import validate_tasks_file

app = typer.Typer(name="hinglish-bench", help="Hinglish agent benchmark CLI.")
config_app = typer.Typer(help="Inspect effective, secret-safe configuration.")
app.add_typer(config_app, name="config")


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
    skip_existing: Annotated[
        bool,
        typer.Option(
            "--skip-existing",
            help="Skip (model, task, lang, run) entries whose trajectory exists with status=ok.",
        ),
    ] = False,
    task_ids: Annotated[
        str | None,
        typer.Option(
            "--task-ids",
            help="Optional comma-separated subset of task IDs to execute.",
        ),
    ] = None,
) -> None:
    """Execute tasks against reset mock services and write trajectory + state files."""
    config = BenchmarkConfig.from_env()
    if budget_cap_usd is not None:
        config = config.model_copy(update={"budget_cap_usd": budget_cap_usd})

    lang_literal: Language = "hinglish" if lang is LangChoice.hinglish else "english"
    parsed_task_ids = (
        [item.strip() for item in task_ids.split(",") if item.strip()] if task_ids else None
    )

    def _cli_progress(event: dict[str, object]) -> None:
        ev = event.get("event")
        if ev == "run_started":
            typer.echo(
                f"[{event.get('task_index')}/{event.get('task_count')}] "
                f"Starting task={event.get('task_id')} lang={event.get('lang')} "
                f"run={int(str(event.get('run_index', 0))) + 1}/{runs}"
            )
        elif ev == "run_completed":
            typer.echo(
                f"[{event.get('task_index')}/{event.get('task_count')}] "
                f"Finished task={event.get('task_id')} "
                f"run={int(str(event.get('run_index', 0))) + 1}/{runs} "
                f"status={event.get('status')} latency={event.get('latency_seconds', 0):.2f}s "
                f"retries={event.get('retry_count', 0)}"
            )

    try:
        written = run_benchmark(
            task_file=task_file,
            model_name=model,
            runs=runs,
            lang=lang_literal,
            output_dir=output_dir,
            seeds_dir=seeds_dir,
            config=config,
            status_callback=typer.echo,
            progress_callback=_cli_progress,
            skip_existing=skip_existing,
            task_ids=parsed_task_ids,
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
    seeds_dir: Annotated[
        Path, typer.Option("--seeds-dir", help="Directory containing seed JSON files.")
    ] = Path("data/seeds"),
) -> None:
    """Score recorded trajectories and print per-task outcomes and aggregate pass@1."""
    try:
        report = score_trajectory_dir(trajectories_dir, task_file, seeds_dir=seeds_dir)
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"Score failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    for item in report.runs:
        if item.passed:
            status = "PASS"
        elif item.reply_mentions_only_failure:
            status = "FAIL_REPLY_MENTIONS"
        else:
            status = "FAIL"
        reason_text = "; ".join(item.reasons) if item.reasons else "ok"
        flags: list[str] = []
        if not item.cost_known:
            flags.append("cost_known=false")
        if not item.temperature_applied:
            flags.append("temperature_applied=false")
        flag_suffix = f" [{' '.join(flags)}]" if flags else ""
        cause_suffix = ""
        if not item.passed and item.failure_cause is not None:
            show_detail = (
                item.failure_detail
                if item.failure_cause in ("wrong_state", "wrong_date", "invented_args")
                else None
            )
            detail = f"({show_detail})" if show_detail else ""
            cause_suffix = f" failure_cause={item.failure_cause}{detail}"
        paused_suffix = f" paused={item.paused_seconds:.3f}s" if item.paused_seconds > 0 else ""
        typer.echo(
            f"[{status}]{flag_suffix} model={item.model_id} lang={item.lang} "
            f"task={item.task_id} run={item.run_index}{cause_suffix} "
            f"latency={item.latency_seconds:.3f}s model={item.model_seconds:.3f}s "
            f"retries={item.retry_count} retry_wait={item.retry_wait_seconds:.3f}s "
            f"pacing_wait={item.pacing_wait_seconds:.3f}s{paused_suffix} | {reason_text}"
        )

    if report.error_runs:
        typer.echo("\nErrored runs (excluded from pass@1):")
        for err_item in report.error_runs:
            err_kind = f" error_type={err_item.error_type}" if err_item.error_type else ""
            err_cause = f" failure_cause={err_item.failure_cause}" if err_item.failure_cause else ""
            typer.echo(
                f"[ERROR] model={err_item.model_id} lang={err_item.lang} "
                f"task={err_item.task_id} run={err_item.run_index}{err_cause}{err_kind} "
                f"latency={err_item.latency_seconds:.3f}s model={err_item.model_seconds:.3f}s "
                f"retries={err_item.retry_count} retry_wait={err_item.retry_wait_seconds:.3f}s "
                f"pacing_wait={err_item.pacing_wait_seconds:.3f}s | "
                f"{err_item.error_message or 'provider error'}"
            )

    if report.aborted_runs:
        typer.echo("\nAborted runs (excluded from pass@1 and error rate):")
        for aborted_item in report.aborted_runs:
            err_kind = f" error_type={aborted_item.error_type}" if aborted_item.error_type else ""
            ab_cause = (
                f" failure_cause={aborted_item.failure_cause}" if aborted_item.failure_cause else ""
            )
            typer.echo(
                f"[ABORTED] model={aborted_item.model_id} lang={aborted_item.lang} "
                f"task={aborted_item.task_id} run={aborted_item.run_index}{ab_cause}{err_kind} | "
                f"{aborted_item.error_message or 'aborted: circuit breaker'}"
            )

    all_scored = [*report.runs, *report.error_runs]
    unknown_cost_count = sum(1 for item in all_scored if not item.cost_known)
    if unknown_cost_count:
        typer.echo(
            f"Warning: {unknown_cost_count} run(s) had unknown pricing (cost_known=false).",
            err=True,
        )

    for fp_warning in report.fingerprint_warnings:
        typer.echo(f"Warning: {fp_warning}", err=True)

    typer.echo("\nAggregate pass@1:")
    if not report.pass_at_1_by_model_lang:
        typer.echo("  (no non-error runs)")
    for label, value in report.pass_at_1_by_model_lang.items():
        counts = report.model_lang_status_counts.get(label)
        if counts is not None:
            counts_text = (
                f"ok={counts.ok} error={counts.error} aborted={counts.aborted} total={counts.total}"
            )
        else:
            n_ok, n_non_aborted = report.model_lang_counts.get(label, (0, 0))
            counts_text = f"ok={n_ok} error={n_non_aborted - n_ok} aborted=0 total={n_non_aborted}"
        typer.echo(f"  {label}: {value:.3f} {counts_text}")

    for label, (n_ok, n_total) in report.model_lang_counts.items():
        n_err = n_total - n_ok
        if n_total > 0 and (n_err / n_total) > 0.10:
            typer.echo(
                f"Warning: {label} error rate {n_err / n_total:.1%} ({n_err}/{n_total}) "
                "exceeds 10%.",
                err=True,
            )

    for label, counts in report.model_lang_status_counts.items():
        if counts.total > 0 and (counts.aborted / counts.total) > 0.05:
            aborted_rate = counts.aborted / counts.total
            typer.echo(
                f"Warning: {label} aborted rate {aborted_rate:.1%} "
                f"({counts.aborted}/{counts.total}) exceeds 5%; "
                "pass@1 is over a partial set.",
                err=True,
            )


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
    valid_count, errors = validate_tasks_file(tasks_file, seeds_dir=seeds_dir)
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


@app.command()
def show(
    trajectory_file: Annotated[
        Path, typer.Argument(help="Path to a recorded trajectory .jsonl file.")
    ],
) -> None:
    """Print system prompt, messages, tool calls/results, final reply, tokens, and state diff."""
    if not trajectory_file.exists():
        typer.echo(f"Trajectory file not found: {trajectory_file}", err=True)
        raise typer.Exit(code=1)

    records = load_trajectory(trajectory_file)
    if not records:
        typer.echo(f"No records found in {trajectory_file}", err=True)
        raise typer.Exit(code=1)

    state_path = trajectory_file.with_suffix(".state.json")
    state_dump: StateDumpRecord | None = None
    if state_path.exists():
        state_dump = StateDumpRecord.model_validate_json(state_path.read_text(encoding="utf-8"))

    for idx, rec in enumerate(records):
        if idx > 0:
            typer.echo("\n" + "=" * 60)
        typer.echo(
            f"Run: model={rec.model_id} task={rec.task_id} lang={rec.lang} "
            f"run={rec.run_index} status={rec.status} terminated={rec.terminated_reason}"
        )

        system_msgs = [
            _extract_text(m)
            for m in rec.messages
            if m.get("type") == "system" or m.get("role") == "system"
        ]
        typer.echo("\n=== System Prompt ===")
        typer.echo(system_msgs[0] if system_msgs else "(none recorded)")

        typer.echo("\n=== Conversation ===")
        final_reply = ""
        for msg in rec.messages:
            mtype = str(msg.get("type") or msg.get("role") or "unknown")
            text = _extract_text(msg)
            if mtype == "system":
                typer.echo(f"[system] {text}")
            elif mtype in ("human", "user"):
                typer.echo(f"[user] {text}")
            elif mtype in ("ai", "assistant"):
                if text:
                    typer.echo(f"[assistant] {text}")
                    final_reply = text
                for tc in msg.get("tool_calls") or []:
                    args_str = json.dumps(tc.get("args", {}), sort_keys=True, ensure_ascii=False)
                    typer.echo(f"  [tool_call] id={tc.get('id')} {tc.get('name')}({args_str})")
            elif mtype == "tool":
                typer.echo(
                    f"[tool_result] name={msg.get('name')} id={msg.get('tool_call_id')}: {text}"
                )
            else:
                typer.echo(f"[{mtype}] {text}")

        if not rec.messages and rec.tool_calls:
            typer.echo("\n=== Tool Calls ===")
            for tc in rec.tool_calls:
                args_str = json.dumps(tc.get("args", {}), sort_keys=True, ensure_ascii=False)
                typer.echo(f"  [tool_call] id={tc.get('id')} {tc.get('name')}({args_str})")
            for tr in rec.tool_results:
                typer.echo(
                    f"  [tool_result] name={tr.get('name')} "
                    f"id={tr.get('tool_call_id')}: {tr.get('content')}"
                )

        typer.echo("\n=== Final Reply ===")
        typer.echo(final_reply or "(none)")

        typer.echo("\n=== Tokens ===")
        typer.echo(
            f"input_tokens={rec.input_tokens} output_tokens={rec.output_tokens} "
            f"total_tokens={rec.total_tokens}"
        )

        typer.echo("\n=== State Diff (final vs seed) ===")
        if state_dump is None:
            typer.echo(f"(missing state file: {state_path})")
        else:
            diffs = summarize_state_diff(state_dump.seed_state, state_dump.final_state)
            if diffs:
                for line in diffs:
                    typer.echo(line)
            else:
                typer.echo("(no state changes)")


@app.command()
def report(
    trajectories_dir: Annotated[
        Path, typer.Argument(help="Directory containing trajectory JSONL and state dump files.")
    ] = Path("runs"),
    task_file: Annotated[
        Path, typer.Option("--task-file", help="Path to the JSONL task dataset.")
    ] = Path("data/pilot/tasks.jsonl"),
    out: Annotated[
        Path | None, typer.Option("--out", help="Optional path to write Markdown report.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Optional path to write JSON report.")
    ] = None,
    seeds_dir: Annotated[
        Path, typer.Option("--seeds-dir", help="Directory containing seed JSON files.")
    ] = Path("data/seeds"),
) -> None:
    """Generate a statistical Markdown and JSON report over recorded trajectories."""
    try:
        rep = generate_report(trajectories_dir, task_file, seeds_dir=seeds_dir)
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"Report failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    markdown = format_report_markdown(rep)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown + "\n", encoding="utf-8")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(rep.model_dump_json(indent=2) + "\n", encoding="utf-8")

    typer.echo(markdown)


@config_app.command("show")
def config_show() -> None:
    """Print effective settings and provider-key presence without secret values."""
    config = BenchmarkConfig.from_env()
    values = _public_run_config("<not selected>", config)
    values.pop("model_id", None)
    for key in (
        "anthropic_api_key",
        "openai_api_key",
        "google_api_key",
        "openrouter_api_key",
        "nvidia_api_key",
    ):
        values[key.removesuffix("_api_key") + "_key_configured"] = bool(getattr(config, key))
    typer.echo(json.dumps(values, indent=2, ensure_ascii=False))


@app.command()
def doctor(
    task_file: Annotated[Path, typer.Option("--task-file", help="Dataset to preflight.")] = Path(
        "data/pilot/tasks.jsonl"
    ),
    seeds_dir: Annotated[
        Path, typer.Option("--seeds-dir", help="Directory containing seed JSON files.")
    ] = Path("data/seeds"),
) -> None:
    """Check the Python version, task/seed integrity, and provider configuration."""
    failed = False
    python_ok = sys.version_info >= (3, 14)
    typer.echo(
        f"[{('OK' if python_ok else 'FAIL')}] Python {sys.version_info.major}."
        f"{sys.version_info.minor} (requires 3.14+)"
    )
    failed |= not python_ok

    valid_count, errors = validate_tasks_file(task_file, seeds_dir=seeds_dir)
    if errors:
        typer.echo(f"[FAIL] Dataset preflight: {task_file}")
        for error in errors:
            typer.echo(f"  - {error}")
        failed = True
    else:
        typer.echo(f"[OK] Dataset preflight: {valid_count} tasks in {task_file}")

    config = BenchmarkConfig.from_env()
    providers = {
        "Anthropic": config.anthropic_api_key,
        "OpenAI": config.openai_api_key,
        "Google": config.google_api_key,
        "OpenRouter": config.openrouter_api_key,
        "NVIDIA": config.nvidia_api_key,
    }
    configured = [name for name, key in providers.items() if key]
    if configured:
        typer.echo(f"[OK] Provider credentials configured: {', '.join(configured)}")
    else:
        typer.echo("[WARN] No provider credentials configured; model runs cannot start.")
    typer.echo(f"[INFO] Seed directory: {seeds_dir.resolve()}")
    typer.echo(f"[INFO] Run output directory: {Path('runs').resolve()}")
    if failed:
        raise typer.Exit(code=1)


@app.command()
def web(
    host: Annotated[
        str, typer.Option("--host", help="Bind address; 127.0.0.1 keeps the dashboard local.")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1, max=65535)] = 8787,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open the local dashboard in a browser.")
    ] = True,
) -> None:
    """Start the local-first web dashboard for runs, datasets, and task review."""
    if host not in {"127.0.0.1", "localhost"}:
        raise typer.BadParameter("Dashboard host must be 127.0.0.1 or localhost")
    url = f"http://{host}:{port}"
    if open_browser:
        threading.Timer(0.8, webbrowser.open_new_tab, args=(url,)).start()
    try:
        from hinglish_bench.web import serve_dashboard

        serve_dashboard(host=host, port=port)
    except OSError as exc:
        typer.echo(f"Dashboard failed to start: {exc}", err=True)
        raise typer.Exit(code=1) from exc
