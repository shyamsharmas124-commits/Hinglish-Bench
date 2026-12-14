# Bug Audit Report

Audit target: current `hinglish-bench` workspace (`ruff check .`, `ruff format --check .`, `ty check`, and `pytest` all pass: `70 passed, 17 warnings`).
This report documents all remaining verified bugs, regressions, edge cases, and dead/incomplete wiring across the CLI, harness, scoring/reporting, dashboard backend, and modular frontend.

---

## P1 — Functional, Data & Concurrency Bugs

### B-01. CLI `hinglish-bench run` prints zero per-task progress during long runs
- **Where:** `src/hinglish_bench/cli.py:78-88`, `src/hinglish_bench/harness/runner.py:265-266`
- **Details:** `run_benchmark` was updated to emit `run_started` / `run_completed` exclusively through `progress_callback` so `status_callback` stays limited to warnings/circuit-breaker notices. However, `cli.py:run` passes `status_callback=typer.echo` and **no `progress_callback`**, so running `hinglish-bench run` over 30–100 runs prints nothing at all until the entire run finishes (or a warning/skip occurs).
- **Fix:** Pass a concise CLI `progress_callback` in `cli.py:run` that prints `[task_index/task_count] task=... lang=... run=...` on `run_started`/`run_completed` (only when `cli.py` invokes `run_benchmark`, keeping programmatic `status_callback` clean).

### B-02. `generate_report` resolves `reviews.json` incorrectly for `data/authoring/imports/*.jsonl` and ignores inline `task.reviewer_id`
- **Where:** `src/hinglish_bench/scoring/report.py:612-641`
- **Details:**
  1. `review_path` assumes `task_file` is either directly inside `data/authoring/` (`task_file.parent.name == "authoring"`) or one directory sibling to `authoring/` (`task_file.parent.parent / "authoring" / "reviews.json"`). For imported datasets under `data/authoring/imports/<file>.jsonl`, `task_file.parent.name` is `"imports"`, so `review_path` resolves to **`data/authoring/authoring/reviews.json`** (missing file), marking every approved imported task as `"pending review"`.
  2. `has_current_independent_approval` ignores `task.reviewer_id` when no `reviews.json` entry exists, so tasks independently reviewed directly in JSONL (e.g. via CLI/Git PR) are counted as unreviewed in reports.
- **Fix:** Resolve `reviews.json` by locating the `data/authoring/reviews.json` ancestor/root (`task_file` relative to `data/`) and treat valid independent `task.reviewer_id` (not `TBD`/`unknown`/same as `annotator_id`) as reviewed when `reviews.json` has no overriding rejection/staleness record.

### B-03. Open SSE streams (`/api/run/stream`) block clean server shutdown on idle
- **Where:** `src/hinglish_bench/web.py:1313-1340`, `src/hinglish_bench/web.py:1735-1753`
- **Details:** `_stream_run_events` loops `while True` waiting up to `15.0s` inside `manager.wait_for_snapshot_after(...)`. `DashboardManager` has no shutdown flag (`_shutting_down`) notified on server teardown, so `serve_dashboard()` / `server.shutdown()` leaves SSE handler threads sleeping until timeout.
- **Fix:** Add `self._shutting_down = False` and `manager.close()` (setting `_shutting_down = True` and calling `self._stream_cond.notify_all()`), check `_shutting_down` inside `wait_for_snapshot_after` and `_stream_run_events`, and call `manager.close()` in `serve_dashboard()`'s `finally` block.

### B-04. `buildLiveMatrix` cells in the Live Run Monitor have no click handler and are non-interactive `<div>`s
- **Where:** `src/hinglish_bench/dashboard_assets/views/run.js:35-42`
- **Details:** Completed cells in `#live-matrix-host` render `data-matrix-file` and `data-run-id` attributes, but neither `run.js` nor `app.js` binds a click listener to `[data-matrix-file]`. Clicking a completed cell does nothing, and using `<div>` prevents keyboard navigation/activation.
- **Fix:** Render completed cells as `<button type="button" class="matrix-cell ...">` and wire `[data-matrix-file]` clicks to `openInspectorDrawer(filename, runId, dataset)`.

### B-05. `views/overview.js` blocks initial page render on a synchronous 10,000-resample bootstrap `/api/report`
- **Where:** `src/hinglish_bench/dashboard_assets/views/overview.js:10-18`
- **Details:** `renderOverview` awaits `get('/api/report?run_id=' + runs[0].run_id)` before painting any DOM. On larger trajectory batches (`cli-root` with dozens of runs), running 10,000 scipy/numpy bootstrap resamples stalls the Overview route for several seconds on every visit or refresh.
- **Fix:** Render Overview immediately with `/api/datasets`, `/api/runs`, `/api/run`, and `/api/coverage`, then hydrate the latest parity KPIs asynchronously (or add a `?light=1` / cached summary mode on `/api/report` that skips 10,000-resample CIs when only point estimates are needed).

---

## P2 — Dashboard State, UI Wiring & Validation Bugs

### B-06. `appState.mcnemarQuadrant` is dead state and `ModelReport` lacks `collapse_rule`
- **Where:** `src/hinglish_bench/dashboard_assets/state.js:16`, `src/hinglish_bench/dashboard_assets/views/results.js:107-112, 120, 224-230`
- **Details:**
  - `views/results.js:120` passes `m.collapse_rule || ''` into `panel(...)`, but `collapse_rule` lives on `BenchmarkReport` (`report.collapse_rule`), not `ModelReport`, so the model panel subtitle is always blank.
  - `appState.mcnemarQuadrant` (`state.js:16`) is never read or updated; the 2×2 McNemar quadrant cards (`Both pass`, `English only`, `Hinglish only`, `Neither`) are non-clickable `<div>`s instead of interactive filters jumping to those discordant tasks.
  - Changing `#run-picker` (`results.js:250`) leaves `appState.selectedScoreDataset` pinned to the previous run's dataset override rather than resetting cleanly when switching runs.

### B-07. `views/inspect.js` hides `Seed` whenever `Expected` exists and leaves `.diff-added` / `.diff-mismatch` CSS unused
- **Where:** `src/hinglish_bench/dashboard_assets/views/inspect.js:79-97`, `src/hinglish_bench/dashboard_assets/styles.css:253-254`
- **Details:**
  - `renderStateDiffPane` renders only two panes: `Actual Final` and *either* `Expected` (when `eRows.length > 0`) *or* `Seed`. When an expected delta exists, the `Seed` state is hidden, making it harder to tell which rows were newly inserted vs pre-existing seed rows.
  - `.diff-added` and `.diff-mismatch` exist in `styles.css:253-254` but are never applied in `inspect.js`; tables render as large un-highlighted JSON `<pre>` blocks.
  - Module-level `inspectorState.twinMode` stays `true` even after stepping (`j`/`k`) to a run without `paired_twin_filename`.

### B-08. Unescaped error HTML in `app.js` and unstyled `.status-pill.cancelling`
- **Where:** `src/hinglish_bench/dashboard_assets/app.js:64`, `src/hinglish_bench/dashboard_assets/styles.css:72-76`
- **Details:**
  - `main.innerHTML = `<div class="notice error">${err.message}</div>`` interpolates `err.message` directly into `innerHTML` without `esc(...)`.
  - `web.py:495` sets `status = "cancelling"`, while `styles.css` only styles `.running`, `.completed`, `.paused`, `.partial_budget_cap`, `.error`, and `.cancelled` (leaving `cancelling` unstyled grey).

### B-09. `replay_gold_tasks` and `replay_task_preview` ignore `expect_reply_mentions` and English twin replay
- **Where:** `src/hinglish_bench/harness/runner.py:720-795`, `src/hinglish_bench/web.py:926-937`
- **Details:**
  - Both `replay_gold_tasks` and `DashboardManager.replay_task_preview` call `compare_state(...)` without `expect_reply_mentions` and synthesize only `utterance_hinglish_roman` (`AIMessage(content="")` with no final assistant reply), so `expect_reply_mentions` groups are never sanity-checked during `--replay-gold` or preview, and `utterance_english` multi-turn structure is never exercised.
  - In `views/tasks.js:126-135`, clicking `+ New task` sets `id: "draft-001"` silently; if `draft-001` already exists in the authoring dataset, saving overwrites it without a duplicate-ID confirmation.

### B-10. `control.cancelled` overrides `final_status` even if all tasks already completed
- **Where:** `src/hinglish_bench/web.py:424`
- **Details:** If a user clicks Cancel right as the final trajectory finishes, `control.cancelled` is `True` and `_run_worker` records `status: "cancelled"` in `manifest.json` even when `len(all_paths) == total` (all trajectories completed with `status="ok"`).

### B-11. CLI `score` does not display `paused_seconds`
- **Where:** `src/hinglish_bench/cli.py:140-160`
- **Details:** `TrajectoryRecord` and `ScoredRun` now track `paused_seconds`, and `/api/export.csv` + the web Results table expose it, but `cli.py:score` still prints only `latency`, `model`, `retries`, `retry_wait`, and `pacing_wait`.
