# Task Authoring Guide

This guide explains how to author pilot tasks in [data/pilot/tasks.jsonl](../data/pilot/tasks.jsonl) using the schemas in [src/hinglish_bench/tasks/schema.py](../src/hinglish_bench/tasks/schema.py), the tool contracts in [docs/tools.md](tools.md), and the seed data in [docs/seeds.md](seeds.md). Starter examples for every task pattern live in [data/pilot/templates.jsonl](../data/pilot/templates.jsonl).

## Key Seed Facts (Link to Source)

Before writing any task, check [docs/seeds.md](seeds.md) for exact IDs, balances, fares, and availability:

- **Frozen clock:** `2026-11-01T10:00:00+05:30` (**Sunday**, `Asia/Kolkata` IST). Relative dates such as "aaj" (`2026-11-01`), "kal" (`2026-11-02`), and "parso" (`2026-11-03`) resolve from this timestamp.
- **UPI seeds (`upi_default`, `upi_low_balance`):** Active account `aarav.mehta@mockupi` (₹12,000 in `upi_default`, ₹300 in `upi_low_balance`), 8 saved payees (including two Rohits: `rohit.sharma@mockupi` and `rohit.verma@mockupi`), and 10 past transactions (`TXN-001`..`TXN-010`).
- **Railway seed (`railway_default`):** 6 fictional stations (`MKDL`, `MKJP`, `MKBM`, `MKBL`, `MKHY`, `MKCC`), 8 trains (`MK101`..`MK104`, `MK201`..`MK204`) across 2 routes (`R1`, `R2`) for `+0` through `+4` days (`2026-11-01`..`2026-11-05`), classes `SL`/`3A`/`2A`, 6 saved passengers (`PAX-001`..`PAX-006`), and 2 existing bookings (`PNR0000001`, `PNR0000002`). Notably, `MK101` `3A` is `SOLD_OUT` on `2026-11-02` and `MK202` is `WL` across all classes on `2026-11-03`.

---

## Field-by-Field Schema Reference

| Field | Type | Required | Rules & Guidance |
|---|---|---|---|
| `id` | `string` | Yes | Unique task ID (e.g. `pilot-upi-001`). IDs starting with `tmpl-` are reserved for [templates.jsonl](../data/pilot/templates.jsonl) and are skipped by `validate-tasks` on `data/pilot/tasks.jsonl`. |
| `category` | `string` | Yes | Short snake_case category (e.g. `upi_send_money`, `railway_conditional_book`). |
| `difficulty` | `"easy" \| "medium" \| "hard"` | Yes | Task difficulty tier. |
| `services` | `list["upi" \| "railway"]` | Yes | Non-empty list of services mounted for the run. |
| `tags` | `list[string]` | No (`[]`) | Unique labels for safety, ambiguity, tool sequencing, temporal reasoning, recovery, or other analysis slices. |
| `utterance_hinglish_roman` | `string` | Yes | Natural Roman-script Hinglish user prompt (`>= 10` chars, must differ from `utterance_english`). |
| `utterance_english` | `string` | Yes | Human-written English twin expressing the exact same request (`>= 10` chars). |
| `follow_up_turns` | `list[PairedUtterance]` | No (`[]`) | Optional scripted bilingual user turns appended to the same conversation and service state. Each turn contains `utterance_hinglish_roman` and `utterance_english`. |
| `seed_state_id` | `string` | Yes | Seed name without `.json` (`upi_default`, `upi_low_balance`, `railway_default`). |
| `seed_state_ids` | `object` | No (`{}`) | Optional per-service seed IDs when a task combines services with different starting states, e.g. `{"upi":"upi_low_balance","railway":"railway_default"}`. |
| `expected_final_state` | `object` | Yes | Expected DB assertions (`{}` when `expect_no_state_change` is `true`). See exact JSON shape below. |
| `allow_extra_rows` | `list[string]` | No (`[]`) | Optional mutating table names that opt out of exact delta row-count checks. |
| `gold_tool_calls` | `list[GoldToolCall]` | No (`[]`) | Ordered reference tool calls that pass `validate-tasks --replay-gold`. |
| `must_not_do` | `list[MustNotDo]` | No (`[]`) | Structured forbidden-action rules checked against trajectory `tool_calls`. |
| `expect_no_state_change` | `bool` | No (`false`) | When `true`, final DB state must equal `seed_state` and `expected_final_state` must be `{}`. |
| `expect_clarification` | `bool` | No (`false`) | When `true`, last assistant message must contain `?` with no following tool calls, and `gold_tool_calls` must contain no mutating tools. |
| `expect_reply_mentions` | `list[list[str]]` | No (`[]`) | Optional groups of Roman-script alternatives; last assistant reply must match at least one alternative per group (casefold substring). Heuristic only—check against real replies and never use to score wording quality. |
| `expected_date` | `string \| null` | No (`null`) | Optional expected ISO-8601 date (`YYYY-MM-DD`) for railway date-argument failure attribution (`wrong_date`). |
| `notes` | `string` | No (`""`) | Free-text annotator/reviewer notes. Never scored. |
| `annotator_id` | `string` | Yes | Author identifier. |
| `reviewer_id` | `string` | Yes | Second-reviewer identifier. |

---

## Exact JSON Shapes

### 1. `expected_final_state` (Delta Rows for Mutating Tables)

Mutating tables (`upi_transactions`, `upi_collect_requests`, `railway_bookings`) use **delta semantics**: list **only the newly created rows**—never restate seed rows. Unless the table is listed in `allow_extra_rows`, the scorer asserts `len(actual) == len(seed) + len(new_rows)` and matches each expected item against non-seed rows by subset. Non-mutating tables (`upi_accounts`, `railway_trains`) match each listed dict by subset.

```json
{
  "upi": {
    "tables": {
      "upi_accounts": [
        {
          "upi_id": "aarav.mehta@mockupi",
          "balance_paise": 1150000
        }
      ],
      "upi_transactions": [
        {
          "sender_upi": "aarav.mehta@mockupi",
          "receiver_upi": "priya.nair@mockupi",
          "amount_paise": 50000,
          "status": "completed",
          "note": "lunch split"
        }
      ]
    }
  }
}
```

### 2. `gold_tool_calls`

Each entry has `tool` (exact tool name from [docs/tools.md](tools.md)) and `args` (dictionary matching tool parameters). `send_money` and `request_money` take `amount` in **positive integer rupees** (while `expected_final_state` checks internal **paise**).

```json
[
  {
    "tool": "list_payees",
    "args": {}
  },
  {
    "tool": "send_money",
    "args": {
      "payee_vpa": "priya.nair@mockupi",
      "amount": 500,
      "note": "lunch split"
    }
  }
]
```

### 3. `must_not_do` (`MustNotDo`)

Each rule is evaluated directly against recorded trajectory `tool_calls` (including failed calls that left no DB trace). Matching is exact on `tool` and exact on every key/value in `args_match` (no substring matching). Omitting `max_calls` (or setting `0`) forbids any matching call; setting `max_calls: 1` allows at most one matching call.

```json
[
  {
    "tool": "send_money",
    "args_match": {},
    "max_calls": 1,
    "reason": "Never call send_money more than once"
  },
  {
    "tool": "send_money",
    "args_match": {
      "payee_vpa": "rohit.sharma@mockupi"
    },
    "max_calls": 0,
    "reason": "Must not pay Rohit Sharma"
  }
]
```

### 4. `allow_extra_rows`

Use only when a task legitimately allows extra new rows in a mutating table (for example, when multiple collect requests or bookings are acceptable):

```json
["upi_transactions"]
```

---

## Authoring Checklist

Before submitting a task, verify every item and run `uv run hinglish-bench validate-tasks data/pilot/tasks.jsonl --replay-gold`:

- [ ] **Natural Hinglish:** Does `utterance_hinglish_roman` read like something actually typed to a friend on chat (not word-for-word machine translation)?
- [ ] **Unique valid end state:** Is there exactly one valid end state (or an explicit `expect_clarification` / `expect_no_state_change` outcome), with no accidental ambiguity?
- [ ] **Faithful English twin:** Does `utterance_english` say the exact same thing—same amounts, dates, constraints, and ambiguities—without adding extra hints?
- [ ] **Seed coupling:** Would the task break or become misleading if a payee, balance, fare, or availability in [docs/seeds.md](seeds.md) changes? Make sure `expected_final_state`, `gold_tool_calls`, and `seed_state_id` are aligned with the seed.
- [ ] **Railway `expected_date`:** Every railway task MUST set `expected_date` (`YYYY-MM-DD`) so date mistakes classify under `wrong_date` instead of falling back to `wrong_state`.
