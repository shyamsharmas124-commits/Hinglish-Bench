# Critical Review (crique)

This is a product and engineering critique of the current repository, with a concrete improvement for each issue. The project has a useful core: deterministic mock services, explicit tool-call traces, paired language prompts, typed service errors, and an attempt at statistically careful reporting. The main weakness is that the benchmark is presented as more complete and more reproducible than the checked-out data and run metadata support.

## 1. Benchmark coverage and validity

### The pilot size and maturity are overstated

The README, task schema, and tool spec say “30-task pilot,” while the dataset has 11 records. Most of those 11 focus on UPI transfers or railway booking/date handling; there is little coverage of cancellation, waitlists, collection requests, transaction lookup, stateful multi-turn work, or read-only answers. The report can compute confidence intervals, but an 11-task convenience set cannot support strong general claims about Hinglish capability.

**Solution:** align the claim with the actual task count now, and treat 30 as a target. Add a coverage plan by service, operation, difficulty, ambiguity, and safety constraint. Report category counts and show missing categories before any model comparison.

### Annotation provenance is not ready for a benchmark release

The task guide says `reviewer_id` is a second reviewer, but 10 task records use `TBD` and the remaining task uses the same annotator and reviewer. A required string field only ensures a value exists; it does not prove the English/Hinglish pair or expected state was independently checked. Template records contain explicit placeholder text and should remain clearly separated from pilot data.

**Solution:** require distinct annotator and reviewer identities for publishable tasks; add review status, review timestamp, and specific review checks for semantic parity, ambiguity, seed facts, and gold replay. Keep templates in a separate schema/status from released tasks.

### Language parity and naturalness need a review workflow

The code validates that the two utterance strings are different and long enough, but not that they request the same action, constraints, politeness, dates, or level of ambiguity. A mismatch between twins invalidates the paired Hinglish-versus-English comparison.

**Solution:** provide a side-by-side task editor with a parity checklist, linked amount/date/entity highlights, annotator notes, reviewer sign-off, and a replay result. Add human review for natural Roman Hinglish instead of treating string-level checks as evidence of quality.

## 2. Task and seed contracts

### The schema is structurally permissive where benchmark integrity depends on strictness

IDs need only be non-empty; uniqueness, filename safety, seed existence, non-empty scoring oracles, allowed `allow_extra_rows` table names, and gold-call/service compatibility are not validated as a dataset-level contract. The result is that invalid benchmark files can pass ordinary validation and fail much later—or produce vacuous passes and overwritten artifacts.

**Solution:** make `validate-tasks` perform a full preflight: unique safe IDs, resolvable service seeds, valid expected-state tables, at least one scoring assertion, gold arguments against each tool schema, tools mounted by the task, and successful replay where an oracle is provided. Emit all errors in one pass with JSONL line numbers.

### Seed fallback hides authoring mistakes

A missing named seed can silently become the service's default seed. This is convenient for fallback behavior but dangerous for task authoring: the wrong initial state can change success conditions without a clear failure.

**Solution:** make fallback explicit in the task data or CLI. Unknown seed IDs should fail preflight, and the validation output should print the exact seed file chosen for every task.

### Expected states are hand-maintained and hard to review

Task data embeds long JSON state deltas and gold calls inline. This is compact for runtime but error-prone to author, especially with paise conversion, booking passenger IDs, travel dates, and exact row counts.

**Solution:** add a task-authoring command that starts from a seed, runs a proposed gold sequence, shows the state diff, and can save a reviewed expected delta. Display rupees and paise together in the authoring UI while persisting integer paise.

## 3. Harness and service design

### Run identity is not complete

Current fingerprints omit outcome-affecting settings such as step limits and retry/timeout behavior. The model output path also derives from lossy string replacement. Together, these choices can reuse a stale run or overwrite another model's run while metadata makes the file look normal.

**Solution:** define a versioned `RunConfig` record containing provider/model ID, all request settings, effective temperature behavior, prompt version, tool schema, seed hashes, package/service version, and task hash. Derive both filenames and skip keys from a stable hash of that full identity.

### Cost limits behave like late checks, not a reliable cap

The harness knows the cost only after provider usage arrives. It checks the accumulated total before the next run, so a final over-budget task can complete without any warning. Unknown-price runs are useful to include but should not be mistaken for free.

**Solution:** label the current mechanism as a soft cap, show known and unknown costs separately, check after every completion, stop before the next task, and mark the run set as over budget. If provider pricing supports estimates, reserve a per-call estimate with a small safety margin.

### Service semantics are embedded in tool closures

The tool modules mix argument schemas, provider-facing descriptions, validation, SQL access, business rules, and result construction. IDs are generated by counting rows, and status fields are unrestricted strings in persisted models. This makes it harder to evolve seed formats, test boundaries, and keep service behavior consistent.

**Solution:** split service operations into typed domain methods, define status enums and seed validators, centralize deterministic ID generation, and keep LangChain tool functions as thin adapters. Add concurrency-safe ID generation if runs ever share a service database.

### Retry and pacing telemetry is incomplete

Retries and their backoff are recorded, but request-pacer sleeps are not included in `wait_seconds`; users see total latency but cannot tell how much came from pacing. Timeout and retry settings are also absent from the run artifact.

**Solution:** record separate `retry_wait_seconds` and `pacing_wait_seconds`, plus per-attempt timestamps/status. Persist effective timeout, retry, and rate-limit settings with every trajectory.

## 4. Scoring and statistical reporting

### State and trajectory files are trusted as a pair without a consistency check

The two files repeat run identifiers, but scoring ignores the identifiers in the state dump. A moved, copied, or stale state file can silently become the state oracle for another trajectory.

**Solution:** make run artifacts a single record or verify the pair's model/task/language/run IDs and fingerprint before scoring. Prefer atomic writes for paired artifacts.

### Failure-cause labels are heuristics but read like ground truth

Some causes are inferred from error types, date arguments, text, and the first state difference. For example, a valid railway date without a schedule is returned as `InvalidDate`, and any wrong date call can take precedence even if the model later corrected it. These labels can help triage but should not be interpreted as definitive explanations.

**Solution:** separate deterministic facts from heuristic attribution. Store the raw evidence, use distinct service errors, record whether a date was later corrected, and label report counts as inferred causes with a short methodology note.

### Statistical output is stronger than the task set supports

The report includes bootstrap intervals, pass^k, paired McNemar statistics, and category breakdowns. These calculations can be reproducible and still be misleading when categories have one or two tasks or annotations are not independent. The report currently emphasizes metrics more than task coverage and benchmark limitations.

**Solution:** put task count, per-category sample sizes, paired coverage, missing twins, and annotation status beside each headline score. Suppress or label intervals for tiny strata, and include a clear interpretation note that intervals quantify task sampling uncertainty under this set, not population-wide model performance.

### Reproducibility metadata is incomplete

The report records task hash, git commit, SciPy version, run dates, and model parameters, but the trajectory does not preserve all effective harness configuration or resolved provider model revision. The report also omits NumPy version, which participates in bootstrap computation.

**Solution:** persist a versioned experiment manifest and hash it into every trajectory. Include NumPy/SciPy versions, task and seed hashes, exact provider/model identifier, effective request settings, and a warning when any metadata is unavailable.

## 5. CLI and product experience

### Long runs are quiet

The run command does not emit a normal per-task start/completion update; its callback is mainly used for skip and circuit-breaker messages. With many tasks or provider delays, the user cannot tell whether the process is progressing, waiting, or stuck.

**Solution:** show a live task/run counter, model-call step count, retries, current task ID, elapsed time, and known spend. Keep logs structured so a future web UI can consume them.

### The command surface is not discoverable from the README

The README shows the main flow, but leaves advanced settings, provider routing, output naming, retry behavior, seed rules, and failure-cause interpretation scattered across code and test files. Configuration exists in environment variables that `.env.example` does not enumerate.

**Solution:** add a configuration reference with safe defaults, examples for each provider route, run/score/report examples, exit-code behavior, and artifact schemas. Add `config show` and `doctor` commands that show effective settings without exposing API keys.

### There is no frontend yet

The product is a Python CLI; users must know JSONL, environment variables, model IDs, and filesystem outputs to author tasks or inspect a run. That is appropriate for early development but a barrier to reviewers and benchmark collaborators.

**Solution:** build a local-first web app around the existing CLI/core library. Keep the first frontend focused on task validation, live run progress, and result/trajectory inspection; retain file-based import/export so experiments remain auditable.

## 6. Repository organization and delivery

### Core modules have accumulated several responsibilities

The CLI, runner, and state-diff/scoring modules contain substantial presentation, orchestration, persistence, and attribution logic in single files ([cli.py](src/hinglish_bench/cli.py), [runner.py](src/hinglish_bench/harness/runner.py), [state_diff.py](src/hinglish_bench/scoring/state_diff.py)). This raises the cost of reviewing changes to scoring or execution behavior.

**Solution:** split CLI output from orchestration; separate state comparison, trajectory ingestion, failure attribution, and aggregate metrics; define stable public interfaces between those layers.

### Release claims and the shipped data are not kept in sync

The 30-task text appears in multiple files, so one correction can leave stale claims in other docs. The count should come from the dataset or package metadata, not repeated prose.

**Solution:** make the CLI/report print the actual task count and refer to the pilot by a release/version label. Add a documentation consistency check once task counts are generated from metadata.

## Bottom line for review

The deterministic service layer and trace format are a sound base for an auditable benchmark. Before using scores for model comparisons, the highest-value fixes are: establish a fully reviewed task set, enforce task/seed/oracle integrity, make run identity reproducible, and surface the actual limits of the current 11-task sample.
