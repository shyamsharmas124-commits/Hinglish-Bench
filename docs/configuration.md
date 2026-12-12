# Configuration and provider setup

The CLI and local dashboard load environment variables from the process and, when present, the repository `.env` file. Start by copying [`.env.example`](../.env.example) to `.env` and adding only the provider keys you use. The dashboard and `hinglish-bench config show` display whether a key is present; they never print key contents.

## Provider model IDs

Use the exact model ID accepted by the configured provider. Prefix a model ID when the provider cannot be inferred from its name:

```text
anthropic/claude-haiku-5-5
openai/gpt-4o-mini
google/gemini-2.5-flash
openrouter/anthropic/claude-haiku-5-5
nvidia:nvidia/nemotron-3.5-bolt-e4b
```

The model factory supports Anthropic, OpenAI, Google, OpenRouter, and NVIDIA-compatible OpenAI endpoints. Configure credentials with `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`, or `NVIDIA_API_KEY`. `OPENROUTER_BASE_URL` and `NVIDIA_BASE_URL` can override the default compatible endpoints.

## Runtime settings

| Variable | Default | Meaning |
|---|---:|---|
| `HINGLISH_BENCH_BUDGET_CAP_USD` | `5.0` | Soft cap for known token cost across a CLI run. The active provider call may cross it; the runner records the overrun and stops before starting another run. |
| `HINGLISH_BENCH_MAX_STEPS` | `15` | Maximum model/tool loop steps per task, shared across scripted follow-up turns. |
| `HINGLISH_BENCH_REQUEST_TIMEOUT_SECONDS` | `60.0` | Per-request timeout unless an exact or bare model override exists. |
| `HINGLISH_BENCH_MAX_REQUESTS_PER_MINUTE` | `30.0` | Request pacing. Set to `0` to disable pacing. |
| `HINGLISH_BENCH_MAX_RETRIES` | `2` | Retries for transient provider errors. |
| `HINGLISH_BENCH_RETRY_BASE_WAIT_SECONDS` | `1.0` | Exponential backoff base for transient errors. |
| `HINGLISH_BENCH_RATE_LIMIT_MAX_RETRIES` | `5` | Maximum retries for rate-limit responses. |
| `HINGLISH_BENCH_RATE_LIMIT_BASE_WAIT_SECONDS` | `5.0` | Rate-limit exponential backoff base. |
| `HINGLISH_BENCH_RATE_LIMIT_MAX_WAIT_SECONDS` | `60.0` | Maximum single rate-limit wait. |
| `HINGLISH_BENCH_CIRCUIT_BREAKER_THRESHOLD` | `3` | Consecutive provider errors before later tasks are recorded as aborted. |
| `HINGLISH_BENCH_MODEL_TIMEOUTS` | `{}` | JSON mapping of model IDs to timeout seconds. |
| `HINGLISH_BENCH_MODEL_EXTRA_PARAMS` | built-in defaults | JSON mapping of model IDs to provider-specific request parameters. |
| `HINGLISH_BENCH_MODEL_PRICING_USD_PER_1M` | `{}` | JSON mapping of model IDs to input/output USD per million tokens. Overrides repository pricing for that model. |

Temperature is fixed to `0` by the benchmark so model settings remain comparable. Model-specific timeout and extra-parameter maps may be keyed by the complete provider-qualified ID or its bare model ID. Effective settings are written to each trajectory and run manifest after credential-like values are redacted.

## Commands

```bash
uv run hinglish-bench config show
uv run hinglish-bench doctor
uv run hinglish-bench doctor --task-file data/pilot/tasks.jsonl --seeds-dir data/seeds
uv run hinglish-bench validate-tasks data/pilot/tasks.jsonl --replay-gold
uv run hinglish-bench run --task-file data/pilot/tasks.jsonl --model openai/gpt-4o-mini
uv run hinglish-bench web
uv run hinglish-bench web --port 8788 --no-open
```

`doctor` checks the required Python version, task and seed preflight, and configured provider-key presence. It does not make a provider request. `config show` prints JSON with credential presence booleans and secret-free values.

## Artifacts and result interpretation

The CLI writes trajectories and paired state dumps under `runs/`. The dashboard creates one subdirectory and `manifest.json` per run, which can be downloaded from Results. Task data remains JSONL; dashboard-authored tasks are saved under `data/authoring/tasks.jsonl`, imported datasets go under `data/authoring/imports/`, and review status with the last approved task snapshot is stored in `data/authoring/reviews.json`. Results can export a trajectory with its state dump as a ZIP bundle.

Token price metadata is a repository estimate table, not a live quote. The dashboard's provider catalog labels repository estimates and environment overrides separately. Override stale prices with `HINGLISH_BENCH_MODEL_PRICING_USD_PER_1M`, for example `{"gpt-4o-mini":{"input_per_1m":0.15,"output_per_1m":0.60}}`. Runs without a matching price are counted as unknown cost rather than free. The run's budget cap is soft because exact token usage is only available after a provider response.

Trajectory failure causes combine deterministic checks with heuristic attribution. Treat inferred cause labels as triage aids and inspect the stored messages, tool calls, tool results, and state dump before drawing conclusions.
