# Feature & Frontend / UI / UX Suggestions (`suggestion.md`)

Now that the core benchmark fixes and modular dashboard foundation (`dashboard_assets/`) are in place, here are high-value **new features** and **UI/UX polish** to take `hinglish-bench` to the next level.

---

## Part 1: New Benchmark & Harness Features

### 1. CLI Run Batching & Virtual Per-Model Views (`--tag` / `--batch-id`)
- **Why:** Currently all CLI runs saved to `runs/` aggregate into a single `cli-root` bucket, mixing models and experiments together.
- **Feature:** Let `hinglish-bench run` accept `--batch <name>` (or auto-group `cli-root` in the UI by `(model_id, date)` or `cli-root::<model>`), and optionally write a lightweight `<batch>.manifest.json` without breaking flat `runs/*.jsonl` CLI scoring.

### 2. Report Caching & Instant Dashboard Hydration
- **Why:** Recomputing 10,000 bootstrap resamples on every `/api/report` and `/api/compare-matrix` call makes Overview and Matrix views slower as `runs/` grows.
- **Feature:** Cache `BenchmarkReport` in memory + `runs/<run_id>/.report-cache.json` keyed by `(task_file_sha256, source_hash, trajectory mtimes)`, invalidating automatically whenever any file changes.

### 3. Automated Wheel / Asset Packaging & Frontend Smoke Verification
- **Why:** Unbundled `dashboard_assets/` files must be guaranteed to ship inside `uv build` wheels and load cleanly with zero CSP or ES-module path errors.
- **Feature:** Add a CI test verifying `dashboard_assets` inclusion + valid JS/HTML/CSS loading across all `/assets/*` routes.

### 4. Interactive Cost & Token Efficiency Breakdown
- **Why:** Models sometimes pass by burning 8–10 redundant read steps (`get_balance`, `search_trains` repeated) or high output tokens, while failing rate/latency budgets.
- **Feature:** Add a **Token & Step Efficiency** section to `BenchmarkReport` and the dashboard (`median steps/task`, `avg tokens/pass`, `cost per 100 passing tasks`, and `Hinglish vs English token overhead ratio`).

### 5. Automated Task Authoring Lints & Gold Replay Validation of `expect_reply_mentions`
- **Feature:** Validate that `GoldToolCall.turn` never exceeds `1 + len(follow_up_turns)`, support optional `gold_final_reply` on tasks with `expect_reply_mentions` so `--replay-gold` tests reply heuristics too, and warn authors when `expected_date` is missing on a railway task.

### 6. Prompt / System-Instruction A/B Lab
- **Feature:** Allow running a small task subset (`--task-ids hb-cond-001,hb-temp-001`) from both CLI and Dashboard Run Form (`selected_task_ids`) so prompt tweaks and temporal fixes can be tested in seconds before spending API budget on a full dataset.

---

## Part 2: Frontend & UI / UX Improvements

### 1. Make Every Chart & Matrix Cell Interactive (Close Wiring Gaps)
- **Clickable Live Matrix (`views/run.js`):** Turn `.matrix-cell` into real `<button>` elements wired to `openInspectorDrawer(...)` so you can inspect a finished task live while remaining tasks are still executing!
- **Interactive McNemar Quadrants (`views/results.js`):** Make the 4 McNemar cards (`Both pass`, `English only`, `Hinglish only`, `Neither`) toggle `appState.mcnemarQuadrant` and filter the Per-Task Breakdown + Runs table immediately to those discordant tasks.
- **Clickable Per-Task Rows:** Clicking any task row in `Per-task consistency & flips` should jump directly to that task's Hinglish/English trajectories in the Inspector Drawer!

### 2. True Row-Level 3-Way State Diff (`views/inspect.js`)
- Replace the 2-pane raw JSON `<pre>` blocks in `renderStateDiffPane` with a **unified 3-way table**:
  - **Seed Baseline** (dimmed unchanged rows, collapsible)
  - **New / Actual Rows** (green `.diff-added` highlight for valid additions)
  - **Expected vs Actual Mismatches** (red `.diff-mismatch` cell-by-cell comparison showing `got X vs expected Y` inline!)
- Reset `twinMode` gracefully if stepping (`j`/`k`) onto a trajectory with no paired twin, or show a helpful `"No English/Hinglish twin in this batch"` placeholder in the right twin pane.

### 3. Non-Blocking Overview & Live Cost/ETA Telemetry
- **Async Overview Hydration:** Render Overview layout & recent runs instantly, then stream/fetch latest paired Hinglish vs English summary asynchronously with a subtle skeleton loader.
- **Live ETA & Pacing Countdown (`views/run.js`):** Compute live ETA from `(total - completed) * moving_avg_seconds` and display active RPM pacing status (`Next request in 1.4s` / `Paused for 00:42`) cleanly without inflating model latency.

### 4. Guided Visual Task Builder (`views/tasks.js`)
- **Structured `GoldToolCall` & `expect_reply_mentions` Builders:** Instead of raw JSON textareas, provide add/remove rows with tool dropdowns (`send_money`, `book_ticket`, etc.), turn selector (`Turn 1`, `Turn 2`), and keyword chip inputs.
- **Inline Field Validation & Duplicate-ID Guard:** Highlight exact malformed JSON fields inline on change, and auto-increment draft IDs (`draft-001`, `draft-002`) when clicking `+ New task` so existing tasks are never accidentally overwritten.
- **Split-View Diff Highlighting on Entity Parity:** Highlight mismatched numbers, dates, station codes, and VPAs right next to each utterance twin with 1-click **"Copy to twin"** helpers.

### 5. Keyboard-First Command Palette & Focus Polish
- Add `Ctrl+K` / `/` quick-jump palette to switch between `Overview`, `Run`, `Results`, `Tasks`, or jump straight to a `task_id` (`hb-cond-001`) or `run_id` (`cli-root`).
- Trap focus cleanly inside the Inspector Drawer when open, restore focus to the triggering **Inspect** button on `Esc`, and style `.status-pill.cancelling` distinctly (`amber` pulsing dot).
- Add a clean **Dark / High-Contrast Theme Toggle** (`prefers-color-scheme` + manual switch) using CSS variables in `styles.css`.
