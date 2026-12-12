# Documentation

Pilot task specifications and service schemas live in this directory:
- [Task Authoring Guide](task-authoring.md)
- [Pilot Tool Specification](tools.md)
- [Pilot Seed Data Reference](seeds.md)
- [Configuration and Provider Setup](configuration.md)

## Statistical Report (`hinglish-bench report`)

`uv run hinglish-bench report runs --task-file data/pilot/tasks.jsonl --out report.md --json report.json` generates reproducible Markdown and JSON summaries over recorded trajectories (`status == "ok"` only for pass/fail rates; `error` and `aborted` runs are counted separately and excluded from pass rates and paired comparisons).

Per model and language, the report computes:

1. **Task pass rate (majority vote):** Repeated `ok` runs per `(model, task, lang)` are collapsed by majority vote (`passes * 2 > total ok runs`; ties count as fail). Reported with task counts and a 95% task-level bootstrap CI (`10,000` resamples, `seed=42`).
2. **Per-run pass rate:** Fraction of passing `ok` runs across all `ok` runs, with a 95% two-stage bootstrap CI that resamples tasks with replacement and then resamples `ok` runs within each sampled task.
3. **`pass^k` (`k = 1..3`):** Unbiased estimator $\frac{1}{|T_k|}\sum_{t \in T_k} \binom{c_t}{k} / \binom{n_t}{k}$ computed over the set $T_k$ of tasks having $n_t \ge k$ `ok` runs (where $c_t$ is the number of passing runs for task $t$). Tasks with fewer than $k$ `ok` runs are excluded from `pass^k` for that $k$ (and `n` is printed alongside each value).
4. **Per-task breakdown:** Lists `passes/ok_runs`, non-`ok` run counts (`error`, `aborted`), majority-vote status, and a `Flipping` indicator (`0 < passes < ok_runs`) per language so unstable tasks are immediately visible.
5. **Failure-cause counts:** Aggregates deterministic failure causes per language across failed, errored, and aborted runs (`provider_error`, `aborted`, `must_not_do_violated`, `wrong_date`, `invented_args`, `wrong_state`, `asked_instead_of_acting`, `reply_check_failed`, `other`).

For paired Hinglish vs. English comparisons (restricted to tasks with $\ge 1$ `ok` run in **both** languages):

- **Majority-vote collapse (exact McNemar):** `2x2` paired counts (`both_pass`, `english_only`, `hinglish_only`, `neither`), Hinglish-minus-English task pass rate difference with a 95% bootstrap CI, and an exact two-sided McNemar p-value (`scipy.stats.binomtest` on the discordant pairs).
- **Paired per-run difference:** Hinglish per-run pass rate minus English per-run pass rate over paired tasks, with a 95% task-clustered two-stage bootstrap CI (resampling paired tasks, then resampling runs within each `(task, lang)`).
- **Power warning:** When paired task count $n < 20$, the report emits an underpowered warning.
