"""SQLite database manager and seed loader for the mock Railway service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool
from sqlmodel import Session, SQLModel, select

from hinglish_bench.services.base import DEFAULT_FROZEN_TIME_ISO, MockService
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

    def __init__(
        self,
        db_path: Path,
        frozen_time_iso: str = DEFAULT_FROZEN_TIME_ISO,
        *,
        seed_path: Path | None = None,
    ) -> None:
        super().__init__(db_path, frozen_time_iso=frozen_time_iso)
        self._seed_path = seed_path

    def reset_from_seed(self, seed_path: Path) -> None:
        """Recreate the SQLite database file and populate it from a JSON seed."""
        self._seed_path = seed_path
        super().reset_from_seed(seed_path)

    def seed_metadata(self) -> tuple[list[tuple[str, str, str]], list[str]]:
        """Return sorted `(station_code, station_name, city)` tuples and travel classes."""
        preferred_order = ("SL", "3A", "2A")
        if self.db_path.exists():
            with Session(self.engine) as session:
                station_rows = session.exec(select(RailwayStation)).all()
                train_rows = session.exec(select(TrainSchedule)).all()
            stations = sorted(
                ((s.station_code, s.station_name, s.city) for s in station_rows),
                key=lambda item: item[0],
            )
            found_classes = {t.travel_class for t in train_rows}
        else:
            fallback = self._seed_path or Path("data/seeds/railway_default.json")
            if fallback.exists():
                data = json.loads(fallback.read_text(encoding="utf-8"))
                stations = sorted(
                    (
                        (str(s["station_code"]), str(s["station_name"]), str(s["city"]))
                        for s in data.get("stations", [])
                    ),
                    key=lambda item: item[0],
                )
                found_classes = {str(t["travel_class"]) for t in data.get("trains", [])}
            else:
                stations = []
                found_classes = set(preferred_order)

        ordered_classes = [c for c in preferred_order if c in found_classes]
        ordered_classes.extend(sorted(c for c in found_classes if c not in preferred_order))
        if not ordered_classes:
            ordered_classes = list(preferred_order)
        return stations, ordered_classes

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
