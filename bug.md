# Bug Audit

## Scope

Static review of the checked-out `hinglish-bench` repository. Findings below are tied to source locations and describe concrete failure modes or benchmark-integrity gaps. The audit did not modify implementation files, and tests were not run.

Severity: **P1** can corrupt, misrepresent, or silently invalidate a run; **P2** produces wrong behavior or misleading results in a narrower case; **P3** is lower-impact but still actionable.

## Findings

### P1 — Task IDs can escape the run-output directory

`Task.id` accepts any non-empty string ([schema.py](src/hinglish_bench/tasks/schema.py#L66)), and `run_benchmark` inserts it directly into a path ([runner.py](src/hinglish_bench/harness/runner.py#L192)). A task ID containing Windows path separators and `..` segments can make the trajectory and paired state file resolve outside `output_dir`; the writers create parent folders and overwrite files. This becomes an arbitrary-file overwrite risk when a task JSONL is untrusted.

**Fix:** constrain IDs to a safe slug alphabet and independently resolve/check every generated path stays beneath the resolved output directory. Encode or hash IDs for filenames instead of using raw values.

### P1 — Duplicate task IDs silently overwrite runs

The loader appends every valid task without checking ID uniqueness ([loader.py](src/hinglish_bench/tasks/loader.py#L25)). Output paths are keyed by task ID and run index ([runner.py](src/hinglish_bench/harness/runner.py#L192)); the later task overwrites the earlier trajectory and state dump. Scoring also builds a dictionary keyed by task ID, keeping only the last task ([state_diff.py](src/hinglish_bench/scoring/state_diff.py#L253)). A file can validate successfully while its results are lost or scored against the wrong oracle.

**Fix:** reject duplicate IDs during file validation/loading before any model call or write.

### P1 — The configured budget cap can be exceeded without a failure

The cap is checked before a run using the cost accumulated from earlier runs ([runner.py](src/hinglish_bench/harness/runner.py#L200)); cost is added only after the model call finishes ([runner.py](src/hinglish_bench/harness/runner.py#L294)). If the last or only run crosses the cap, the loop ends without checking again, so the CLI reports success. A call that crosses the cap is also necessarily completed before the check can act.

**Fix:** document the limit as a soft cap or add a post-run over-budget status/warning and stop before starting another run. For a hard cap, reserve a conservative per-call budget before invocation and record any unavoidable overshoot explicitly.

### P1 — The advertised 30-task pilot contains 11 tasks

The README, schema docstring, and tool specification call this a 30-task pilot ([README.md](README.md#L3), [schema.py](src/hinglish_bench/tasks/schema.py#L1), [tools.md](docs/tools.md#L3)), but `data/pilot/tasks.jsonl` contains 11 records. Pass rates and paired-language statistics therefore describe an 11-task set, not the stated 30-task pilot.

**Fix:** either add the missing 19 reviewed tasks or change all counts and claims to 11 until the full set exists. Expose the loaded task count prominently in CLI and report output.

### P2 — A task with no scoring assertions can pass vacuously

The schema accepts `expected_final_state: {}` with both `expect_no_state_change` and `expect_clarification` false and no `expect_reply_mentions` ([schema.py](src/hinglish_bench/tasks/schema.py#L73)). In that case `compare_state` has no mismatch to check and returns pass unless a forbidden action is separately listed ([state_diff.py](src/hinglish_bench/scoring/state_diff.py#L172), [state_diff.py](src/hinglish_bench/scoring/state_diff.py#L194)). This lets a malformed task count as a success regardless of the assistant's answer or state changes.

**Fix:** require at least one objective oracle: expected state, no-state-change, clarification, or reply criteria. Add a clear exception only for explicitly unscored/template records.

### P2 — `--skip-existing` reuses results after run-affecting config changes

The run fingerprint includes task, prompt, tools, seeds, temperature, model params, and package version ([fingerprint.py](src/hinglish_bench/harness/fingerprint.py#L108)), but not `max_steps`, timeout, retry policy, or other harness settings. `run_benchmark` passes only temperature and model params into the fingerprint ([runner.py](src/hinglish_bench/harness/runner.py#L185)) even though `max_steps` changes execution ([runner.py](src/hinglish_bench/harness/runner.py#L263)). With `--skip-existing`, a successful trajectory from one step limit can be reused under another and treated as current.

**Fix:** fingerprint all outcome-affecting run settings and the harness/service implementation revision; persist that config in the trajectory and compare it when skipping.

### P2 — Scoring can report false fingerprint warnings for custom model params

Trajectories preserve the actual `model_params` ([trajectory.py](src/hinglish_bench/harness/trajectory.py#L53)), and run fingerprints use the configured values ([runner.py](src/hinglish_bench/harness/runner.py#L185)). Scoring instead reconstructs the fingerprint with a fresh default `BenchmarkConfig` ([state_diff.py](src/hinglish_bench/scoring/state_diff.py#L264), [state_diff.py](src/hinglish_bench/scoring/state_diff.py#L279)). Runs produced with `HINGLISH_BENCH_MODEL_EXTRA_PARAMS` can therefore get a “fingerprint differs” warning even when the task, seed, and recorded parameters are unchanged.

**Fix:** use the trajectory's recorded model parameters when rebuilding its fingerprint, and include a run-config fingerprint so warnings compare like-for-like.

### P2 — Distinct model IDs can map to the same output filename

`_sanitize_model_id` replaces `/`, `:`, and spaces with non-injective strings ([runner.py](src/hinglish_bench/harness/runner.py#L48)). For example, `openai/foo/bar` and `openai/foo__bar` both become `openai__foo__bar`; running both into one directory overwrites the first model's trajectory and state file.

**Fix:** use a reversible filename encoding or append a stable hash of the original model ID, and verify that existing files' embedded `model_id` matches before overwrite/skip.

### P2 — Unknown seed names silently use a default seed

`resolve_seed_path` tries the requested name and then falls back to `<service>_default.json` ([fingerprint.py](src/hinglish_bench/harness/fingerprint.py#L23)). A typo such as `upi_low_balanc` can therefore run against `upi_default` rather than fail, changing the task's starting balance and invalidating its expected state while appearing successful.

**Fix:** only use the default for an explicit `default` alias; otherwise raise a seed-resolution error. Validate every task's service/seed references before running or replaying gold calls.

### P2 — Valid but unsupported railway dates are returned as `InvalidDate`

After parsing a valid date and finding a valid train/class, `_lookup_schedule` returns `InvalidDateError` when there is no schedule row for that date ([railway/tools.py](src/hinglish_bench/services/railway/tools.py#L369)). The date can be valid ISO while simply outside the seed's service range. This gives the model the wrong recovery hint, and the failure classifier treats `InvalidDate` as an invented argument ([state_diff.py](src/hinglish_bench/scoring/state_diff.py#L27)).

**Fix:** use a distinct `ScheduleNotFound`/`NoServiceOnDate` result, or make the error message and classifier distinguish malformed dates from valid dates without service.

### P2 — State dumps are not checked against trajectory metadata

`StateDumpRecord` stores model, task, language, and run index ([trajectory.py](src/hinglish_bench/harness/trajectory.py#L58)), but scoring loads the adjacent state file and uses its `final_state` without comparing those identifiers to the trajectory record ([state_diff.py](src/hinglish_bench/scoring/state_diff.py#L267)). A stale or accidentally paired `.state.json` can silently score a different run's state.

**Fix:** compare all four identifiers before scoring and reject mismatched pairs with a file-specific error.

### P2 — UPI amount schemas do not enforce strict integer values

`send_money` and `request_money` declare `amount: int` without strict validation ([upi/tools.py](src/hinglish_bench/services/upi/tools.py#L96), [upi/tools.py](src/hinglish_bench/services/upi/tools.py#L130)). Pydantic's permissive integer coercion can accept booleans/numeric strings as rupee amounts, despite the contract saying a positive integer rupee amount. In particular, `true` can become `1` and trigger a real mock transfer/request.

**Fix:** use a strict positive integer type or an explicit validator that rejects booleans and non-integer JSON values before executing the action.

## Review limitations

- No tests or provider calls were run; findings are from source, docs, and dataset inspection.
- The service APIs are deterministic mocks; this audit does not validate the realism of provider pricing or external model availability.
