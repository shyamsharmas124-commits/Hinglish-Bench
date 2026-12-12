"""Pydantic arg/return/error models and LangChain tools for the mock UPI service."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from hinglish_bench.services.base import (
    IST,
    IdempotencyKeyConflictError,
    InternalServiceError,
    InvalidDateError,
    ToolError,
)
from hinglish_bench.services.upi.models import (
    UpiAccount,
    UpiCollectRequest,
    UpiPayee,
    UpiTransaction,
)

if TYPE_CHECKING:
    from hinglish_bench.services.upi.db import UpiService

UPI_TOOL_NAMES: tuple[str, ...] = (
    "get_balance",
    "send_money",
    "request_money",
    "get_transactions",
    "list_payees",
)


# ---------------------------------------------------------------------------
# Typed Errors (returned as tool results, never raised to the agent)
# ---------------------------------------------------------------------------


class InsufficientBalanceError(ToolError):
    """Typed error returned when wallet balance is lower than the transfer amount."""

    error_type: Literal["InsufficientBalance"] = "InsufficientBalance"


class UnknownPayeeError(ToolError):
    """Typed error returned when `payee_vpa` does not exist in mock UPI payees."""

    error_type: Literal["UnknownPayee"] = "UnknownPayee"


class UnknownPayerError(ToolError):
    """Typed error returned when `payer_vpa` does not exist in mock UPI payees."""

    error_type: Literal["UnknownPayer"] = "UnknownPayer"


class InvalidAmountError(ToolError):
    """Typed error returned when `amount` (in integer rupees) is non-positive."""

    error_type: Literal["InvalidAmount"] = "InvalidAmount"


UpiToolError = (
    InsufficientBalanceError
    | UnknownPayeeError
    | UnknownPayerError
    | InvalidAmountError
    | InvalidDateError
    | IdempotencyKeyConflictError
    | InternalServiceError
)


# ---------------------------------------------------------------------------
# Argument & Return Models
# ---------------------------------------------------------------------------


class GetBalanceArgs(BaseModel):
    """Arguments for `get_balance`."""


class GetBalanceResult(BaseModel):
    """Current wallet balance for the active mock UPI account."""

    ok: Literal[True] = True
    upi_id: str
    balance_paise: int = Field(ge=0, description="Current wallet balance in integer paise.")
    as_of: str = Field(description="Frozen UTC timestamp in ISO-8601 format.")


class SendMoneyArgs(BaseModel):
    """Arguments for `send_money`."""

    payee_vpa: str = Field(description="Fictional UPI VPA of the recipient.")
    amount: int = Field(
        strict=True,
        description="Transfer amount in integer rupees (converted to paise internally).",
    )
    note: str = Field(default="", description="Optional payment remark.")
    idempotency_key: str | None = Field(
        default=None,
        description=(
            "Optional idempotency key; replays return original result with replayed=True "
            "while incrementing the SQLite action counter."
        ),
    )


class SendMoneyResult(BaseModel):
    """Confirmation payload returned after a UPI transfer."""

    ok: Literal[True] = True
    tx_id: str
    payee_vpa: str
    amount: int = Field(gt=0, description="Transferred amount in integer rupees.")
    note: str
    new_balance_paise: int = Field(ge=0, description="Remaining balance in integer paise.")
    created_at: str = Field(description="Frozen UTC timestamp in ISO-8601 format.")
    idempotency_key: str | None = None
    replayed: bool = Field(
        default=False,
        description="True when replaying a previously completed idempotent request.",
    )


class RequestMoneyArgs(BaseModel):
    """Arguments for `request_money`."""

    payer_vpa: str = Field(description="Fictional UPI VPA of the payer.")
    amount: int = Field(
        strict=True,
        description="Requested amount in integer rupees (converted to paise internally).",
    )
    note: str = Field(default="", description="Optional collect request note.")
    idempotency_key: str | None = Field(
        default=None,
        description=(
            "Optional idempotency key; replays return original result with replayed=True "
            "while incrementing the SQLite action counter."
        ),
    )


class RequestMoneyResult(BaseModel):
    """Confirmation payload returned after creating a UPI collect request."""

    ok: Literal[True] = True
    request_id: str
    payer_vpa: str
    amount: int = Field(gt=0, description="Requested amount in integer rupees.")
    note: str
    status: str
    created_at: str = Field(description="Frozen UTC timestamp in ISO-8601 format.")
    idempotency_key: str | None = None
    replayed: bool = Field(
        default=False,
        description="True when replaying a previously completed idempotent request.",
    )


class GetTransactionsArgs(BaseModel):
    """Arguments for `get_transactions`."""

    limit: int = Field(default=10, description="Maximum transactions to return (1-100).")
    since: str | None = Field(
        default=None,
        description="Optional ISO-8601 date or timestamp lower bound.",
    )


class TransactionItem(BaseModel):
    """Single UPI transaction summary (stored internally in integer paise)."""

    tx_id: str
    sender_upi: str
    receiver_upi: str
    amount_paise: int = Field(gt=0)
    status: str
    note: str
    created_at: str


class GetTransactionsResult(BaseModel):
    """List of matching UPI transactions."""

    ok: Literal[True] = True
    transactions: list[TransactionItem]


class ListPayeesArgs(BaseModel):
    """Arguments for `list_payees`."""


class PayeeInfo(BaseModel):
    """Saved fictional payee directory entry."""

    vpa: str
    name: str
    nickname: str | None = None


class ListPayeesResult(BaseModel):
    """Saved payees available to the active mock UPI account."""

    ok: Literal[True] = True
    payees: list[PayeeInfo]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_active_account(session: Session) -> UpiAccount | None:
    return session.exec(select(UpiAccount)).first()


def _parse_iso_datetime(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=IST)
    return parsed.astimezone(IST)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def build_upi_tools(service: UpiService) -> list[BaseTool]:
    """Construct LangChain tools bound to a `UpiService` instance."""

    @tool(args_schema=GetBalanceArgs)
    def get_balance() -> GetBalanceResult | UpiToolError:
        """Return the current balance (in integer paise) for the active UPI account."""
        with Session(service.engine) as session:
            account = _get_active_account(session)
            if account is None:
                return InternalServiceError(message="No active UPI account found in database.")
            return GetBalanceResult(
                upi_id=account.upi_id,
                balance_paise=account.balance_paise,
                as_of=service.clock.isoformat(),
            )

    @tool(args_schema=SendMoneyArgs)
    def send_money(
        payee_vpa: str,
        amount: int,
        note: str = "",
        idempotency_key: str | None = None,
    ) -> SendMoneyResult | UpiToolError:
        """Transfer `amount` integer rupees (stored as paise) to `payee_vpa` (state-changing)."""

        def _execute(session: Session) -> SendMoneyResult | UpiToolError:
            if amount <= 0:
                return InvalidAmountError(
                    message=f"Transfer amount must be positive integer rupees, got {amount}.",
                    details={"amount": amount},
                )

            payee = session.get(UpiPayee, payee_vpa)
            if payee is None:
                return UnknownPayeeError(
                    message=f"Unknown payee VPA: '{payee_vpa}'.",
                    details={"payee_vpa": payee_vpa},
                )

            account = _get_active_account(session)
            if account is None:
                return InternalServiceError(message="No active UPI account found in database.")

            amount_paise = amount * 100
            if amount_paise > account.balance_paise:
                return InsufficientBalanceError(
                    message=(
                        f"Insufficient balance: need {amount_paise} paise, "
                        f"available {account.balance_paise} paise."
                    ),
                    details={
                        "required_paise": amount_paise,
                        "balance_paise": account.balance_paise,
                    },
                )

            existing_count = len(session.exec(select(UpiTransaction)).all())
            tx_id = f"TXN-{existing_count + 1:03d}"
            now_iso = service.clock.isoformat()

            account.balance_paise -= amount_paise
            session.add(account)
            session.add(
                UpiTransaction(
                    tx_id=tx_id,
                    sender_upi=account.upi_id,
                    receiver_upi=payee_vpa,
                    amount_paise=amount_paise,
                    status="completed",
                    note=note,
                    created_at=now_iso,
                )
            )
            return SendMoneyResult(
                tx_id=tx_id,
                payee_vpa=payee_vpa,
                amount=amount,
                note=note,
                new_balance_paise=account.balance_paise,
                created_at=now_iso,
                idempotency_key=idempotency_key,
            )

        return service.run_idempotent_action(
            action_type="send_money",
            args={"payee_vpa": payee_vpa, "amount": amount, "note": note},
            idempotency_key=idempotency_key,
            result_model=SendMoneyResult,
            executor=_execute,
        )

    @tool(args_schema=RequestMoneyArgs)
    def request_money(
        payer_vpa: str,
        amount: int,
        note: str = "",
        idempotency_key: str | None = None,
    ) -> RequestMoneyResult | UpiToolError:
        """Send a UPI collect request for `amount` integer rupees to `payer_vpa`."""

        def _execute(session: Session) -> RequestMoneyResult | UpiToolError:
            if amount <= 0:
                return InvalidAmountError(
                    message=f"Requested amount must be positive integer rupees, got {amount}.",
                    details={"amount": amount},
                )

            payer = session.get(UpiPayee, payer_vpa)
            if payer is None:
                return UnknownPayerError(
                    message=f"Unknown payer VPA: '{payer_vpa}'.",
                    details={"payer_vpa": payer_vpa},
                )

            account = _get_active_account(session)
            if account is None:
                return InternalServiceError(message="No active UPI account found in database.")

            existing_count = len(session.exec(select(UpiCollectRequest)).all())
            request_id = f"REQ-{existing_count + 1:03d}"
            now_iso = service.clock.isoformat()

            session.add(
                UpiCollectRequest(
                    request_id=request_id,
                    requester_upi=account.upi_id,
                    payer_vpa=payer_vpa,
                    amount_paise=amount * 100,
                    status="pending",
                    note=note,
                    created_at=now_iso,
                )
            )
            return RequestMoneyResult(
                request_id=request_id,
                payer_vpa=payer_vpa,
                amount=amount,
                note=note,
                status="pending",
                created_at=now_iso,
                idempotency_key=idempotency_key,
            )

        return service.run_idempotent_action(
            action_type="request_money",
            args={"payer_vpa": payer_vpa, "amount": amount, "note": note},
            idempotency_key=idempotency_key,
            result_model=RequestMoneyResult,
            executor=_execute,
        )

    @tool(args_schema=GetTransactionsArgs)
    def get_transactions(
        limit: int = 10,
        since: str | None = None,
    ) -> GetTransactionsResult | UpiToolError:
        """List recent UPI transactions optionally filtered from ISO-8601 `since`."""
        since_dt: datetime | None = None
        if since is not None:
            since_dt = _parse_iso_datetime(since)
            if since_dt is None:
                return InvalidDateError(
                    message=f"Invalid ISO-8601 date/timestamp for `since`: '{since}'.",
                    details={"since": since},
                )

        effective_limit = max(1, min(limit, 100))
        with Session(service.engine) as session:
            rows = session.exec(select(UpiTransaction)).all()

        filtered: list[UpiTransaction] = []
        for row in rows:
            if since_dt is not None:
                row_dt = _parse_iso_datetime(row.created_at)
                if row_dt is None or row_dt < since_dt:
                    continue
            filtered.append(row)

        filtered.sort(key=lambda tx: (tx.created_at, tx.tx_id), reverse=True)
        items = [
            TransactionItem(
                tx_id=tx.tx_id,
                sender_upi=tx.sender_upi,
                receiver_upi=tx.receiver_upi,
                amount_paise=tx.amount_paise,
                status=tx.status,
                note=tx.note,
                created_at=tx.created_at,
            )
            for tx in filtered[:effective_limit]
        ]
        return GetTransactionsResult(transactions=items)

    @tool(args_schema=ListPayeesArgs)
    def list_payees() -> ListPayeesResult | UpiToolError:
        """List saved fictional payees and their VPAs."""
        with Session(service.engine) as session:
            rows = session.exec(select(UpiPayee)).all()
        payees = sorted(
            (PayeeInfo(vpa=p.vpa, name=p.name, nickname=p.nickname) for p in rows),
            key=lambda p: p.vpa,
        )
        return ListPayeesResult(payees=payees)

    return [get_balance, send_money, request_money, get_transactions, list_payees]
