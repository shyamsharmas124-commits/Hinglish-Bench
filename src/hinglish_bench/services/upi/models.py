"""SQLModel tables and schema stubs for the mock UPI service."""

from __future__ import annotations

from sqlmodel import Field, SQLModel


class UpiAccount(SQLModel, table=True):
    """Fictional UPI user account and wallet balance (stored in integer paise)."""

    __tablename__ = "upi_accounts"

    upi_id: str = Field(primary_key=True)
    holder_name: str
    balance_paise: int = Field(default=0, ge=0)


class UpiPayee(SQLModel, table=True):
    """Saved fictional payee directory entry."""

    __tablename__ = "upi_payees"

    vpa: str = Field(primary_key=True)
    name: str
    nickname: str | None = Field(default=None)


class UpiTransaction(SQLModel, table=True):
    """Recorded UPI payment transaction (amount stored in integer paise)."""

    __tablename__ = "upi_transactions"

    tx_id: str = Field(primary_key=True)
    sender_upi: str
    receiver_upi: str
    amount_paise: int = Field(gt=0)
    status: str = Field(default="completed")
    note: str = Field(default="")
    created_at: str


class UpiCollectRequest(SQLModel, table=True):
    """Recorded UPI collect request (amount stored in integer paise)."""

    __tablename__ = "upi_collect_requests"

    request_id: str = Field(primary_key=True)
    requester_upi: str
    payer_vpa: str
    amount_paise: int = Field(gt=0)
    status: str = Field(default="pending")
    note: str = Field(default="")
    created_at: str


class UpiActionCounter(SQLModel, table=True):
    """Idempotency replay cache and double-action counter stored in the UPI SQLite DB."""

    __tablename__ = "upi_action_counters"

    action_key: str = Field(primary_key=True)
    action_type: str
    call_count: int = Field(default=0, ge=0)
    last_called_at: str
    args_hash: str | None = Field(default=None)
    response_json: str | None = Field(default=None)


class UpiServiceState(SQLModel, table=True):
    """Frozen clock and seed metadata persisted in the UPI SQLite DB."""

    __tablename__ = "upi_service_state"

    key: str = Field(primary_key=True)
    value: str
