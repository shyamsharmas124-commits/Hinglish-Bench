"""SQLite database manager and seed loader for the mock Railway service."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool
from sqlmodel import Session, SQLModel

from hinglish_bench.services.base import MockService
from hinglish_bench.services.railway.models import (
    RailwayActionCounter,
    RailwayBooking,
    RailwayPassenger,
    RailwayServiceState,
    RailwayStation,
    TrainSchedule,
)
from hinglish_bench.services.railway.tools import build_railway_tools


class RailwayService(MockService):
    """Deterministic SQLite-backed mock Railway service."""

    service_name = "railway"

    def _models(self) -> list[type[SQLModel]]:
        return [
            RailwayStation,
            RailwayPassenger,
            TrainSchedule,
            RailwayBooking,
            RailwayActionCounter,
            RailwayServiceState,
        ]

    def _counter_model(self) -> type[RailwayActionCounter]:
        return RailwayActionCounter

    def _load_seed_data(self, session: Session, seed_data: dict[str, Any]) -> None:
        session.add(RailwayServiceState(key="frozen_time", value=self.clock.isoformat()))
        session.add(
            RailwayServiceState(key="seed_id", value=str(seed_data.get("seed_id", "default")))
        )

        for station in seed_data.get("stations", []):
            session.add(RailwayStation(**station))

        for passenger in seed_data.get("passengers", []):
            session.add(RailwayPassenger(**passenger))

        for train in seed_data.get("trains", []):
            session.add(TrainSchedule(**train))

        for booking in seed_data.get("bookings", []):
            session.add(RailwayBooking(**booking))

        for counter in seed_data.get("action_counters", []):
            session.add(RailwayActionCounter(**counter))

    def get_tools(self) -> list[BaseTool]:
        """Return stub Railway tools."""
        return build_railway_tools(self)
