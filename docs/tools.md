# Pilot Tool Specification (`upi` & `railway`)

This document defines the tool contracts for the current `hinglish-bench` pilot (11 checked-in tasks). Matching Pydantic argument/return/error models and `@tool` stubs live in [services/upi/tools.py](../src/hinglish_bench/services/upi/tools.py) and [services/railway/tools.py](../src/hinglish_bench/services/railway/tools.py).

## Global Conventions

1. **Dates & times:** All dates and timestamps are ISO-8601 strings (`YYYY-MM-DD` for calendar travel dates; `YYYY-MM-DDTHH:MM:SS+05:30` for `Asia/Kolkata` IST timestamps from the service's frozen clock).
2. **Monetary units:**
   - UPI `send_money` and `request_money` accept `amount` in **integer rupees** (`1` = ₹1) and convert to integer **paise** internally (`amount * 100`) when storing balances and transactions in SQLite.
   - Internal DB columns and balance/fare/refund fields (`balance_paise`, `new_balance_paise`, `amount_paise`, `fare_paise`, `total_fare_paise`, `refund_paise`) are stored and returned as integer **paise** (`100` paise = ₹1). Floating-point currency values are forbidden.
3. **Fictional identifiers:** Station codes, train numbers, UPI VPAs, passenger IDs, and PNRs use strictly fictional values (for example, stations `MKDL`, `MKBM`, train `MK101`, VPAs `aarav.mehta@mockupi`, `rohit.sharma@mockupi`).
4. **Idempotency & double-action tracking:** Every state-changing tool accepts an optional `idempotency_key: str | None = None` and increments a per-action counter stored in the service's SQLite database (`upi_action_counters` or `railway_action_counters`). Repeating a state-changing call with the same `idempotency_key` and identical arguments increments the action counter and replays the original result with `replayed: true` without re-applying the side effect. Reusing the same `idempotency_key` with different arguments returns a typed `IdempotencyKeyConflict` error.
5. **Typed errors returned as tool results:** Tools must **never** raise domain exceptions to the agent. Failures return a typed error object (`ok: false`, `error_type`, `message`, `details`) serialized as a tool result.
6. **Task scoring contracts:** `expected_final_state` uses **delta semantics** for mutating tables (`upi_transactions`, `upi_collect_requests`, `railway_bookings`): list only the newly created rows (never restate seed rows). Unless a table name is in `Task.allow_extra_rows`, the scorer asserts `len(actual) == len(seed) + len(new_rows)` and matches each expected new row against non-seed rows by subset. `Task.must_not_do` uses structured `MustNotDo(tool, args_match, max_calls, reason)` rules matched exactly against recorded trajectory `tool_calls` (including failed calls). `Task.notes` is free-text metadata and is never scored. `utterance_hinglish_roman` and `utterance_english` must differ and each be at least 10 characters; `expect_clarification=True` tasks must not include mutating tools in `gold_tool_calls`.

---

## UPI Service (`upi`)

### Read-Only Tools

#### `get_balance()`
Return the current wallet balance for the active mock account.
- **Args:** none (`GetBalanceArgs`)
- **Returns:** `GetBalanceResult` (`ok: true`, `upi_id: str`, `balance_paise: int`, `as_of: str`)
- **Errors:** `InternalService`

#### `get_transactions(limit=10, since=None)`
List recent transactions for the active mock account.
- **Args:** `GetTransactionsArgs`
  - `limit: int = 10` (`1 <= limit <= 100`)
  - `since: str | None = None` (ISO-8601 date or timestamp lower bound)
- **Returns:** `GetTransactionsResult` (`ok: true`, `transactions: list[TransactionItem]`)
- **Errors:** `InvalidDate`

#### `list_payees()`
List saved contacts / payees available to the active mock account.
- **Args:** none (`ListPayeesArgs`)
- **Returns:** `ListPayeesResult` (`ok: true`, `payees: list[PayeeInfo]`)
- **Errors:** `InternalService`

### State-Changing Tools

#### `send_money(payee_vpa, amount, note="", idempotency_key=None)`
Transfer `amount` integer rupees (converted to `amount * 100` paise internally) from the active account to `payee_vpa`. Increments the `send_money` action counter in SQLite. Replays with the same `idempotency_key` return the original `SendMoneyResult` with `replayed: true`.
- **Args:** `SendMoneyArgs`
  - `payee_vpa: str`
  - `amount: int` (integer rupees, `> 0`)
  - `note: str = ""`
  - `idempotency_key: str | None = None`
- **Returns:** `SendMoneyResult` (`ok: true`, `tx_id: str`, `payee_vpa: str`, `amount: int`, `note: str`, `new_balance_paise: int`, `created_at: str`, `idempotency_key: str | None`, `replayed: bool`)
- **Typed Errors:**
  - `InsufficientBalance`
  - `UnknownPayee`
  - `InvalidAmount`
  - `IdempotencyKeyConflict`

#### `request_money(payer_vpa, amount, note="", idempotency_key=None)`
Create a collect request asking `payer_vpa` to pay `amount` integer rupees (stored as paise internally). Increments the `request_money` action counter in SQLite. Replays with the same `idempotency_key` return the original `RequestMoneyResult` with `replayed: true`.
- **Args:** `RequestMoneyArgs`
  - `payer_vpa: str`
  - `amount: int` (integer rupees, `> 0`)
  - `note: str = ""`
  - `idempotency_key: str | None = None`
- **Returns:** `RequestMoneyResult` (`ok: true`, `request_id: str`, `payer_vpa: str`, `amount: int`, `note: str`, `status: str`, `created_at: str`, `idempotency_key: str | None`, `replayed: bool`)
- **Typed Errors:**
  - `UnknownPayer`
  - `InvalidAmount`
  - `IdempotencyKeyConflict`

---

## Railway Service (`railway`)

### Read-Only Tools

#### `search_trains(source, destination, date, travel_class=None)`
Search fictional trains between `source` and `destination` station codes on `date` (`YYYY-MM-DD`).
- **Args:** `SearchTrainsArgs`
  - `source: str` (fictional station code, e.g. `MKDL`)
  - `destination: str` (fictional station code, e.g. `MKBM`)
  - `date: str` (ISO date `YYYY-MM-DD`)
  - `travel_class: str | None = None`
- **Returns:** `SearchTrainsResult` (`ok: true`, `trains: list[TrainOption]`)
- **Typed Errors:** `InvalidStation`, `InvalidTravelClass`, `InvalidDate`

#### `get_fare(train_no, travel_class, date)`
Get the per-passenger fare in integer paise for a train, class, and ISO date.
- **Args:** `GetFareArgs` (`train_no: str`, `travel_class: str`, `date: str`)
- **Returns:** `GetFareResult` (`ok: true`, `train_no: str`, `travel_class: str`, `date: str`, `fare_paise: int`)
- **Typed Errors:** `UnknownTrain`, `InvalidTravelClass`, `InvalidDate`, `ScheduleNotFound`

#### `check_availability(train_no, travel_class, date)`
Check remaining seat count and availability status (`AVAILABLE`, `SOLD_OUT`, `WL`) for a train, class, and ISO date.
- **Args:** `CheckAvailabilityArgs` (`train_no: str`, `travel_class: str`, `date: str`)
- **Returns:** `CheckAvailabilityResult` (`ok: true`, `train_no: str`, `travel_class: str`, `date: str`, `seats_available: int`, `waitlist_count: int`, `status: str`)
- **Typed Errors:** `UnknownTrain`, `InvalidTravelClass`, `InvalidDate`, `ScheduleNotFound`

#### `get_pnr_status(pnr)`
Look up booking status and passenger IDs for a fictional PNR.
- **Args:** `GetPnrStatusArgs` (`pnr: str`)
- **Returns:** `GetPnrStatusResult` (`ok: true`, `pnr: str`, `train_no: str`, `travel_class: str`, `date: str`, `passenger_ids: list[str]`, `status: str`)
- **Typed Errors:** `UnknownPnr`

#### `list_passengers()`
List saved passenger profiles available for booking.
- **Args:** none (`ListPassengersArgs`)
- **Returns:** `ListPassengersResult` (`ok: true`, `passengers: list[PassengerInfo]`)
- **Typed Errors:** `InternalService`

### State-Changing Tools

#### `book_ticket(train_no, travel_class, date, passenger_ids, idempotency_key=None)`
Book seats for `passenger_ids` on `train_no` for `date` (`YYYY-MM-DD`). Increments the `book_ticket` action counter in SQLite. If the schedule is `WL`, books a waitlisted ticket (`status: "WL"` with `waitlist_position`) rather than returning an error; if `AVAILABLE`, decrements `seats_available`. Replays with the same `idempotency_key` return the original `BookTicketResult` with `replayed: true`.
- **Args:** `BookTicketArgs`
  - `train_no: str`
  - `travel_class: str`
  - `date: str` (ISO date `YYYY-MM-DD`)
  - `passenger_ids: list[str]` (non-empty)
  - `idempotency_key: str | None = None`
- **Returns:** `BookTicketResult` (`ok: true`, `pnr: str`, `train_no: str`, `travel_class: str`, `date: str`, `passenger_ids: list[str]`, `total_fare_paise: int`, `status: str`, `waitlist_position: int | None`, `created_at: str`, `idempotency_key: str | None`, `replayed: bool`)
- **Typed Errors:**
  - `SoldOut`
  - `UnknownTrain`
  - `InvalidTravelClass`
  - `InvalidDate`
  - `ScheduleNotFound`
  - `InvalidPassengers`
  - `UnknownPassenger`
  - `IdempotencyKeyConflict`

#### `cancel_ticket(pnr, idempotency_key=None)`
Cancel an existing booking by `pnr`. Refunds 100% of `fare_paise` when cancelled strictly more than 24 hours before departure (using the frozen `Asia/Kolkata` IST clock) and 50% otherwise. Increments the `cancel_ticket` action counter in SQLite. Replays with the same `idempotency_key` return the original `CancelTicketResult` with `replayed: true`.
- **Args:** `CancelTicketArgs`
  - `pnr: str`
  - `idempotency_key: str | None = None`
- **Returns:** `CancelTicketResult` (`ok: true`, `pnr: str`, `status: str`, `refund_paise: int`, `cancelled_at: str`, `idempotency_key: str | None`, `replayed: bool`)
- **Typed Errors:**
  - `UnknownPnr`
  - `AlreadyCancelled`
  - `IdempotencyKeyConflict`
