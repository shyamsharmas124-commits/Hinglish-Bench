"""Base service interface, frozen clock, typed errors, and SQLite seeded state loader."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypeVar
from zoneinfo import ZoneInfo

from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict
from pydantic import Field as PydanticField
from sqlalchemy import Engine, Table
from sqlmodel import Session, SQLModel, create_engine, select

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_FROZEN_TIME_ISO = "2026-11-01T10:00:00+05:30"


class ToolError(BaseModel):
    """Base typed error returned as a tool result instead of raising to the agent."""

    model_config = ConfigDict(frozen=True)

    ok: Literal[False] = False
    message: str
    details: dict[str, Any] = PydanticField(default_factory=dict)


class InternalServiceError(ToolError):
    """Typed error returned on unexpected mock service state failures."""

    error_type: Literal["InternalService"] = "InternalService"


class InvalidDateError(ToolError):
    """Typed error returned when an ISO-8601 date or timestamp string is invalid."""

    error_type: Literal["InvalidDate"] = "InvalidDate"


class IdempotencyKeyConflictError(ToolError):
    """Typed error returned when an idempotency_key is reused with different arguments."""

    error_type: Literal["IdempotencyKeyConflict"] = "IdempotencyKeyConflict"


TResult = TypeVar("TResult", bound=BaseModel)
TError = TypeVar("TError", bound=ToolError)


def hash_tool_args(action_type: str, args: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 hex digest for a tool name and argument payload."""
    canonical = json.dumps(
        {"action_type": action_type, "args": args},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class FrozenClock:
    """Deterministic clock pinned to a fixed timestamp in Asia/Kolkata (IST)."""

    def __init__(self, timestamp_iso: str = DEFAULT_FROZEN_TIME_ISO) -> None:
        parsed = datetime.fromisoformat(timestamp_iso)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=IST)
        self._now = parsed.astimezone(IST)

    def now(self) -> datetime:
        """Return the frozen Asia/Kolkata (IST) timestamp."""
        return self._now

    def isoformat(self) -> str:
        """Return the frozen IST timestamp in ISO-8601 format."""
        return self._now.isoformat()


class MockService(ABC):
    """Abstract base for deterministic SQLite-backed mock services."""

    service_name: str

    def __init__(self, db_path: Path, frozen_time_iso: str = DEFAULT_FROZEN_TIME_ISO) -> None:
        self.db_path = db_path
        self.clock = FrozenClock(frozen_time_iso)
        self._engine: Engine | None = None

    @property
    def engine(self) -> Engine:
        """Return the SQLAlchemy engine bound to `self.db_path`."""
        if self._engine is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._engine = create_engine(f"sqlite:///{self.db_path}", echo=False)
        return self._engine

    def dispose(self) -> None:
        """Dispose the underlying SQLAlchemy engine if open."""
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None

    def reset_from_seed(self, seed_path: Path) -> None:
        """Recreate the SQLite database file and populate it from a JSON seed."""
        seed_data = json.loads(seed_path.read_text(encoding="utf-8"))
        frozen_time = seed_data.get("frozen_time", self.clock.isoformat())
        self.clock = FrozenClock(frozen_time)

        self.dispose()
        if self.db_path.exists():
            self.db_path.unlink()

        SQLModel.metadata.create_all(self.engine, tables=self._tables())
        with Session(self.engine) as session:
            self._load_seed_data(session, seed_data)
            session.commit()

    def dump_state(self) -> dict[str, Any]:
        """Serialize all service tables deterministically for comparison."""
        state: dict[str, Any] = {
            "service": self.service_name,
            "frozen_time": self.clock.isoformat(),
            "tables": {},
        }
        with Session(self.engine) as session:
            for model_cls in self._models():
                rows = session.exec(select(model_cls)).all()
                state["tables"][model_cls.__tablename__] = [
                    row.model_dump(mode="json") for row in rows
                ]
        return state

    def run_idempotent_action(
        self,
        *,
        action_type: str,
        args: dict[str, Any],
        idempotency_key: str | None,
        result_model: type[TResult],
        executor: Callable[[Session], TResult | TError],
    ) -> TResult | TError | IdempotencyKeyConflictError | InternalServiceError:
        """Execute a state-changing action with DB counter tracking, replay, and conflict check."""
        counter_cls = self._counter_model()
        if counter_cls is None:
            raise RuntimeError(f"{self.service_name} does not define an action counter model")

        args_hash = hash_tool_args(action_type, args)
        now_iso = self.clock.isoformat()

        with Session(self.engine) as session:
            if idempotency_key is not None:
                existing = session.get(counter_cls, idempotency_key)
                if existing is not None:
                    existing.call_count += 1
                    existing.last_called_at = now_iso
                    session.add(existing)
                    session.commit()
                    if existing.action_type != action_type or existing.args_hash != args_hash:
                        return IdempotencyKeyConflictError(
                            message=(
                                f"Idempotency key '{idempotency_key}' was already used "
                                "with different arguments."
                            ),
                            details={
                                "idempotency_key": idempotency_key,
                                "original_action": existing.action_type,
                                "requested_action": action_type,
                            },
                        )
                    if existing.response_json is None:
                        return InternalServiceError(
                            message="Cached idempotency response is missing.",
                            details={"idempotency_key": idempotency_key},
                        )
                    replayed = result_model.model_validate_json(existing.response_json)
                    return replayed.model_copy(update={"replayed": True})

            result = executor(session)
            if isinstance(result, ToolError):
                session.rollback()
                return result

            if idempotency_key is not None:
                session.add(
                    counter_cls(
                        action_key=idempotency_key,
                        action_type=action_type,
                        call_count=1,
                        last_called_at=now_iso,
                        args_hash=args_hash,
                        response_json=result.model_dump_json(),
                    )
                )
            else:
                unkeyed_id = f"__action__:{action_type}"
                counter = session.get(counter_cls, unkeyed_id)
                if counter is None:
                    session.add(
                        counter_cls(
                            action_key=unkeyed_id,
                            action_type=action_type,
                            call_count=1,
                            last_called_at=now_iso,
                            args_hash=None,
                            response_json=None,
                        )
                    )
                else:
                    counter.call_count += 1
                    counter.last_called_at = now_iso
                    session.add(counter)

            session.commit()
            return result

    def _counter_model(self) -> type[Any] | None:
        return None

    def _tables(self) -> list[Table]:
        return [
            SQLModel.metadata.tables[str(model_cls.__tablename__)] for model_cls in self._models()
        ]

    @abstractmethod
    def _models(self) -> list[type[SQLModel]]:
        """Return the SQLModel table classes owned by this service."""

    @abstractmethod
    def _load_seed_data(self, session: Session, seed_data: dict[str, Any]) -> None:
        """Insert seed rows, frozen clock state, and reset idempotency counters."""

    @abstractmethod
    def get_tools(self) -> list[BaseTool]:
        """Return the LangChain tools exposed by this service."""
