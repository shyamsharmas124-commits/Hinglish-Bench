# Feature and Frontend Suggestions

The repository currently ships a Python CLI and JSONL artifacts; it has no frontend. Suggestions below are ordered so an initial interface can improve task review and experiment visibility without hiding the benchmark's underlying files or scoring rules.

## Highest priority: local experiment dashboard

### 1. Run setup wizard

Create a step-by-step form for:

- Selecting a task dataset and seed directory.
- Choosing provider, exact model ID, language, runs per task, and output folder.
- Setting step limits, timeout, retry/rate settings, and budget cap.
- Checking required API key presence without ever displaying key contents.
- Showing task count, estimated request count, known pricing availability, and the limitations of any estimate before launch.

Add a final review screen that displays the effective configuration as a downloadable manifest. This makes hidden environment-variable settings visible and repeatable.

### 2. Live run monitor

Show a task/run queue with `queued`, `running`, `passed`, `failed`, `errored`, `aborted`, and `skipped` states. For the active task, display model step, tool call/result, retry/backoff, pacing delay, elapsed time, and cumulative known/unknown cost. Add pause/cancel controls and a clear indication when the circuit breaker or budget limit stops the run.

### 3. Results explorer

Provide a compact overview per model and language, then let reviewers drill into:

- Task-level outcomes and flipping tasks.
- Failure causes with evidence and whether the label is heuristic.
- Paired Hinglish/English outcomes and confidence intervals.
- Category coverage and per-category sample sizes.
- Missing or errored language twins.

Keep the raw metric definitions one click away; do not present a single aggregate score without task count and paired coverage.

### 4. Trajectory inspector

Display the original Hinglish and English prompts side by side, followed by the system prompt, model messages, tool calls, tool results, final state changes, and scoring reasons. Add filters for state-changing calls, errors, retries, and forbidden-action matches. Allow exporting a single trajectory plus its state dump as a bundle.

## High priority: task authoring and review

### 5. Bilingual task editor

Build a structured editor for task ID, category, difficulty, services, seed, both utterances, expected state, gold calls, forbidden actions, and reply expectations. Show paired language fields together and highlight likely mismatches in names, amounts, dates, train class, and conditions.

### 6. Validation and gold replay panel

Run schema checks, unique-ID checks, seed resolution, tool-argument validation, expected-state checks, and gold replay from the editor. Present errors inline with JSONL line/field references. Show a readable state diff rather than forcing authors to hand-edit nested JSON.

### 7. Reviewer workflow

Track draft, needs-review, approved, and rejected states. Require a distinct reviewer for release, capture review notes and timestamp, and compare the current version against the reviewed version. Keep templates clearly marked so placeholder examples cannot be mistaken for benchmark items.

## Medium priority: experiment and dataset management

### 8. Experiment manifest and comparison

Save task/seed hashes, package and harness version, model identifier, effective config, environment-safe provider metadata, and run date in a manifest. Let users compare two manifests and highlight any changed variables before interpreting score differences.

### 9. Dataset coverage view

Visualize task counts across service, operation, difficulty, ambiguity, state-changing/read-only behavior, and language pair status. Warn when categories have too few tasks for a stable comparison or when annotations are incomplete.

### 10. Import/export and sharing

Support JSONL import/export, Markdown/JSON report downloads, and CSV summaries. Add a shareable redacted report mode that omits prompt content and sensitive path details while retaining hashes and aggregate metrics.

## Later feature ideas

- Add more deterministic service domains and composable cross-service tasks.
- Add multi-turn conversations where clarification answers become part of the same trajectory.
- Add task tags for safety, ambiguity, temporal reasoning, tool sequencing, and recovery after tool errors.
- Add replay comparisons across prompt versions and harness versions.
- Add provider catalog metadata, including tool-calling support and pricing source/date, with a way to override stale data.
- Add an API boundary around the existing core so a web UI can start, observe, stop, score, and export runs without reimplementing benchmark logic.

## UI/UX principles

- Use a left navigation for **Runs**, **Tasks**, **Datasets**, and **Settings**.
- Keep the main page focused on the selected workflow; avoid showing raw JSON until the user opens an advanced view.
- Preserve exact source values next to friendly labels, especially model IDs, service IDs, paise, dates, and task IDs.
- Provide keyboard navigation, visible focus states, screen-reader labels, and layouts that work on narrow screens.
- Use text labels and icons together for status; never rely on color alone.
- Make expensive or irreversible actions clear with a review step and a visible budget/status summary.
- Give every metric a definition and sample size near the value.
