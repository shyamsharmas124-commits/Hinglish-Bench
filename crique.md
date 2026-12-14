# Critical Review (`crique.md`)

A critical architectural, statistical, UX, and engineering review of the current `hinglish-bench` codebase, paired with concrete solutions for every issue.

---

## 1. CLI vs Web Dashboard UX & Telemetry Parity

### Critique 1A: CLI `run` lost live per-task console feedback
Splitting `progress_callback` from `status_callback` fixed test isolation (`status_callback` now only gets notices/warnings), **but** `cli.py:run` was never updated to attach a `progress_callback`. Users running `uv run hinglish-bench run ... --runs 3` in a terminal see a silent prompt for minutes until completion.

- **Solution:** Pass a lightweight CLI `progress_callback` in `cli.py:run` (`run_started` / `run_completed` / `budget_exceeded`) so interactive terminal users get clear `[i/N] task=... lang=... status=... latency=...` lines while `status_callback` remains strictly for warnings/circuit-breaker notices.

### Critique 1B: `cli-root` lumps all CLI runs together as one flat bucket
Surfacing root `runs/*.jsonl` as `cli-root` makes CLI trajectories visible in the UI, which is a huge step forward. However, if a developer runs 3 different models into `runs/` over a week, `cli-root` bundles all of them into one un-splittable collection — `Compare` cannot compare two CLI models directly unless they were saved into separate `--output-dir` folders.

- **Solution:** Group root `runs/*.jsonl` logically in `list_runs()` either by `model_id` (e.g., virtual views `cli-root::<sanitized_model_id>`) alongside `"cli-root (all)"`, or let `run_benchmark` write lightweight batch `.manifest.json` / `.meta` files per CLI invocation!

---

## 2. Statistical & Reporting Pipeline

### Critique 2A: Overview triggers an uncached 10,000-resample bootstrap on every load
`views/overview.js` awaits full `/api/report` (which calls `generate_report(..., bootstrap_resamples=10_000)`) just to show 3 headline numbers on the Overview page. As `runs/` grows across models and tasks, Overview navigation becomes sluggish.

- **Solution:**
  1. Add an in-memory / disk-cached report cache keyed by `(run_id, task_file_sha256, latest_traj_mtime)` inside `DashboardManager` so repeated Overview/Results/Matrix visits are instantaneous.
  2. Render Overview shell + recent runs immediately and hydrate KPI cards asynchronously.

### Critique 2B: `reviews.json` vs JSONL `reviewer_id` source-of-truth mismatch
`report.py:612-641` checks `reviews.json` using a fragile relative-path heuristic (`data/authoring/authoring/reviews.json` bug on `imports/`) and ignores `task.reviewer_id` inside the `.jsonl` file itself. Meanwhile, `tasks.jsonl` committed in Git carries `reviewer_id` directly on each task row.

- **Solution:** Fix `reviews.json` path resolution relative to `data/authoring/reviews.json`, and treat `task.reviewer_id` (when valid, non-`TBD`, and `!= task.annotator_id`) as authoritative if no newer `reviews.json` rejection/staleness entry overrides it.

### Critique 2C: Multi-turn `follow_up_turns` remain untested in English & reply-mention checks
`replay_gold_tasks` replays only `utterance_hinglish_roman` and never checks `expect_reply_mentions` or `utterance_english` turn parity.

- **Solution:** Replay both `hinglish` and `english` utterance sequences during `--replay-gold` (or validate turn counts match `max(gc.turn)` <= `1 + len(follow_up_turns)`), and warn if `gold_tool_calls` references a turn index beyond `1 + len(follow_up_turns)`.

---

## 3. Backend Server & Lifecycle (`web.py`)

### Critique 3A: Monolithic 1,750-line `web.py` mixes domain logic, HTTP routing, and SSE streaming
`web.py` currently combines `DashboardManager` (run lifecycle, scoring, report building, authoring, triage, zip export) with `_DashboardHandler` HTTP/SSE boilerplate in a single 1,750-line file.

- **Solution:** Split `web.py` cleanly into:
  - `dashboard/manager.py` (state, run worker, SSE condition/shutdown, authoring/triage persistence)
  - `dashboard/reports.py` (scoring, comparison matrix, CSV/redacted exports)
  - `dashboard/server.py` (`_DashboardHandler`, `create_dashboard_server`, `serve_dashboard`)

### Critique 3B: SSE shutdown & connection cleanup
Open `/api/run/stream` connections wait up to `15s` in `wait_for_snapshot_after` with no shutdown signal, delaying `Ctrl+C` or clean server teardown.

- **Solution:** Add `_shutting_down` flag + `manager.close()` notified via `_stream_cond.notify_all()` on shutdown, and terminate SSE cleanly when `server` closes.

### Critique 3C: Cancel race at run completion
If cancellation arrives right as the final trajectory finishes, `control.cancelled` flips `manifest["status"]` to `"cancelled"` even when 100% of planned trajectories completed (`web.py:424`).

- **Solution:** Only record `"cancelled"` when `len(all_paths) < expected_total` (or `any` trajectory has `error_type == "cancelled"`); otherwise mark `"completed"` with a `cancel_requested_after_completion: true` note.

---

## 4. Frontend Engineering & UI/UX Gaps (`dashboard_assets/`)

### Critique 4A: Raw JSON textareas in the Task Editor remain error-prone
While `allow_extra_rows`, `expected_date`, and `reviewer_id` sync improved, `follow_up_turns`, `gold_tool_calls`, `expected_final_state`, `must_not_do`, and `expect_reply_mentions` are still raw JSON `<textarea>`s. A single trailing comma causes an opaque `JSON.parse` failure without highlighting which field broke.

- **Solution:** Wrap JSON field parsing with per-field error highlighting (`field-error` border + exact field name), and add structured visual editors for `gold_tool_calls` (tool dropdown + arg editor + turn selector) and `expect_reply_mentions` (chip-group builder).

### Critique 4B: Inspector `3-Way State Snapshot` is still 2-column raw JSON
`inspect.js` hides `Seed` whenever `Expected` is present and dumps full JSON arrays instead of computing row/cell diffs using the unused `.diff-added` / `.diff-mismatch` styles.

- **Solution:** Render a real 3-column or unified row-level diff (`Seed` baseline vs `Actual` vs `Expected`) that dims unchanged seed rows, highlights added rows in green (`.diff-added`), and marks mismatched fields inline in red (`.diff-mismatch`).

### Critique 4C: Unwired interactive elements in `run.js` and `results.js`
- Live Matrix cells (`data-matrix-file`) in `run.js` look clickable but have no event handler.
- McNemar 2×2 cells in `results.js` and `appState.mcnemarQuadrant` in `state.js` are disconnected.
- Switching `#run-picker` preserves stale `appState.selectedScoreDataset` from the prior run.

- **Solution:** Wire `[data-matrix-file]` buttons to `openInspectorDrawer`, make McNemar quadrant cards interactive filters over the per-task / per-run views, and reset `selectedScoreDataset` when switching runs.

### Critique 4D: No automated JS / browser smoke tests
`tests/test_web_dashboard.py` tests Python HTTP/SSE/API behavior thoroughly, but the ES module frontend (`dashboard_assets/*.js`) has no syntax/DOM verification in CI.

- **Solution:** Add a lightweight check in `pytest` (or optional Node/Playwright smoke check) verifying all ES module imports in `dashboard_assets/` resolve cleanly, CSP headers allow every asset, and `uv build --wheel` bundles `dashboard_assets/` properly.
