# hinglish-bench

`hinglish-bench` is a benchmark of human-written, code-mixed Roman Hinglish multi-step agent tasks paired with English twins and evaluated against deterministic SQLite-backed mock Indian services (UPI and railway). The checked-in pilot currently contains 11 tasks; see the task coverage and review counts in generated reports.

## Install

```bash
uv sync --locked
cp .env.example .env
```

## Run

```bash
uv run hinglish-bench validate-tasks data/pilot/tasks.jsonl
uv run hinglish-bench doctor
uv run hinglish-bench config show
uv run hinglish-bench run --task-file data/pilot/tasks.jsonl --model claude-haiku-5-5 --runs 1 --lang hinglish
uv run hinglish-bench score runs --task-file data/pilot/tasks.jsonl
uv run hinglish-bench show runs/<trajectory>.jsonl
uv run hinglish-bench report runs --task-file data/pilot/tasks.jsonl --out report.md --json report.json
uv run hinglish-bench web
```

See [docs/README.md](docs/README.md) for report metrics and statistical definitions.
See [docs/configuration.md](docs/configuration.md) for provider setup and safe configuration inspection. `hinglish-bench web` opens a local dashboard for runs, task review, validation, replay, and result inspection.

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

## License

Code is licensed under [Apache-2.0](LICENSE). Benchmark task data and seed datasets are licensed under CC-BY-4.0.
