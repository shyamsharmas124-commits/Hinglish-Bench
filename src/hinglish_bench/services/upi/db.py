"""SQLite database manager and seed loader for the mock UPI service."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool
from sqlmodel import Session, SQLModel

from hinglish_bench.services.base import MockService
from hinglish_bench.services.upi.models import (
    UpiAccount,
    UpiActionCounter,
    UpiCollectRequest,
    UpiPayee,
    UpiServiceState,
    UpiTransaction,
)
from hinglish_bench.services.upi.tools import build_upi_tools


class UpiService(MockService):
    """Deterministic SQLite-backed mock UPI service."""

    service_name = "upi"

    def _models(self) -> list[type[SQLModel]]:
        return [
            UpiAccount,
            UpiPayee,
            UpiTransaction,
            UpiCollectRequest,
            UpiActionCounter,
            UpiServiceState,
        ]

    def _counter_model(self) -> type[UpiActionCounter]:
        return UpiActionCounter

    def _load_seed_data(self, session: Session, seed_data: dict[str, Any]) -> None:
        session.add(UpiServiceState(key="frozen_time", value=self.clock.isoformat()))
        session.add(UpiServiceState(key="seed_id", value=str(seed_data.get("seed_id", "default"))))

        for account in seed_data.get("accounts", []):
            session.add(UpiAccount(**account))

        for payee in seed_data.get("payees", []):
            session.add(UpiPayee(**payee))

        for tx in seed_data.get("transactions", []):
            session.add(UpiTransaction(**tx))

        for req in seed_data.get("collect_requests", []):
            session.add(UpiCollectRequest(**req))

        for counter in seed_data.get("action_counters", []):
            session.add(UpiActionCounter(**counter))

    def get_tools(self) -> list[BaseTool]:
        """Return UPI tools bound to this service instance."""
        return build_upi_tools(self)
