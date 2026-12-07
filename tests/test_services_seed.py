"""Tests for deterministic SQLite seed loading and reset across all pilot seeds."""

from __future__ import annotations

from pathlib import Path

import pytest

from hinglish_bench.services.base import MockService
from hinglish_bench.services.railway.db import RailwayService
from hinglish_bench.services.upi.db import UpiService


@pytest.mark.parametrize(
    ("service_cls", "seed_file"),
    [
        (UpiService, Path("data/seeds/upi_default.json")),
        (UpiService, Path("data/seeds/upi_low_balance.json")),
        (RailwayService, Path("data/seeds/railway_default.json")),
    ],
)
def test_every_seed_loads_and_resets_deterministically(
    tmp_path: Path,
    service_cls: type[MockService],
    seed_file: Path,
) -> None:
    """Every seed file loads into SQLite and produces identical state across repeated resets."""
    service_a = service_cls(db_path=tmp_path / f"{seed_file.stem}_a.sqlite")
    service_b = service_cls(db_path=tmp_path / f"{seed_file.stem}_b.sqlite")

    try:
        service_a.reset_from_seed(seed_file)
        first_state = service_a.dump_state()

        service_a.reset_from_seed(seed_file)
        second_state = service_a.dump_state()

        service_b.reset_from_seed(seed_file)
        other_db_state = service_b.dump_state()

        assert first_state == second_state == other_db_state
    finally:
        service_a.dispose()
        service_b.dispose()


def test_upi_seeds_contents(tmp_path: Path) -> None:
    """Verify UPI default and low-balance seed balances, payees, and transactions."""
    upi_default = UpiService(db_path=tmp_path / "upi_default.sqlite")
    upi_low = UpiService(db_path=tmp_path / "upi_low.sqlite")
    try:
        upi_default.reset_from_seed(Path("data/seeds/upi_default.json"))
        default_tables = upi_default.dump_state()["tables"]
        assert default_tables["upi_accounts"][0]["balance_paise"] == 1_200_000
        payees = default_tables["upi_payees"]
        assert len(payees) == 8
        rohits = [p for p in payees if p["name"].startswith("Rohit ")]
        assert len(rohits) == 2
        assert len({p["vpa"] for p in rohits}) == 2
        assert len([p for p in payees if "Kabir" in p["name"] or "Kabir" in p["nickname"]]) == 1
        assert len([p for p in payees if "Neha" in p["name"] or "Neha" in p["nickname"]]) == 1
        assert len(default_tables["upi_transactions"]) == 10

        upi_low.reset_from_seed(Path("data/seeds/upi_low_balance.json"))
        low_tables = upi_low.dump_state()["tables"]
        assert low_tables["upi_accounts"][0]["balance_paise"] == 30_000
    finally:
        upi_default.dispose()
        upi_low.dispose()


def test_railway_seed_contents(tmp_path: Path) -> None:
    """Verify Railway seed stations, trains, +0..+4 dates, fares, and availability."""
    railway = RailwayService(db_path=tmp_path / "railway.sqlite")
    try:
        railway.reset_from_seed(Path("data/seeds/railway_default.json"))
        tables = railway.dump_state()["tables"]

        assert len(tables["railway_stations"]) == 6
        assert all("Mock" not in s["station_name"] for s in tables["railway_stations"])
        assert all("Mock" not in s["city"] for s in tables["railway_stations"])
        assert len(tables["railway_passengers"]) == 6

        trains = tables["railway_trains"]
        train_numbers = {t["train_number"] for t in trains}
        classes = {t["travel_class"] for t in trains}
        expected_dates = {
            "2026-11-01",
            "2026-11-02",
            "2026-11-03",
            "2026-11-04",
            "2026-11-05",
        }
        assert len(train_numbers) == 8
        assert len({t["route_id"] for t in trains}) == 2
        assert classes == {"SL", "3A", "2A"}
        assert {t["travel_date"] for t in trains} == expected_dates
        assert len(trains) == 8 * 3 * 5
        assert all(100_000 <= t["fare_paise"] <= 250_000 for t in trains)

        for train_no in train_numbers:
            for cls in classes:
                dates_for_pair = {
                    t["travel_date"]
                    for t in trains
                    if t["train_number"] == train_no and t["travel_class"] == cls
                }
                assert dates_for_pair == expected_dates

        mk101_3a_day_plus_1 = [
            t
            for t in trains
            if t["train_number"] == "MK101"
            and t["travel_class"] == "3A"
            and t["travel_date"] == "2026-11-02"
        ]
        assert len(mk101_3a_day_plus_1) == 1
        assert mk101_3a_day_plus_1[0]["availability_status"] == "SOLD_OUT"
        assert mk101_3a_day_plus_1[0]["seats_available"] == 0

        mk202_day_plus_2 = [
            t for t in trains if t["train_number"] == "MK202" and t["travel_date"] == "2026-11-03"
        ]
        assert len(mk202_day_plus_2) == 3
        assert all(row["availability_status"] == "WL" for row in mk202_day_plus_2)
        assert all(row["seats_available"] == 0 for row in mk202_day_plus_2)
    finally:
        railway.dispose()


def test_all_read_tools_leave_dump_state_equal_to_seed(tmp_path: Path) -> None:
    """After calling every read tool on UPI and Railway, dump_state equals the seed."""
    upi = UpiService(db_path=tmp_path / "upi_ro.sqlite")
    railway = RailwayService(db_path=tmp_path / "rail_ro.sqlite")
    try:
        upi.reset_from_seed(Path("data/seeds/upi_default.json"))
        railway.reset_from_seed(Path("data/seeds/railway_default.json"))

        upi_seed = upi.dump_state()
        rail_seed = railway.dump_state()

        upi_tools = {t.name: t for t in upi.get_tools()}
        upi_tools["get_balance"].invoke({})
        upi_tools["list_payees"].invoke({})
        upi_tools["get_transactions"].invoke({"limit": 10, "since": "2026-10-25"})

        rail_tools = {t.name: t for t in railway.get_tools()}
        rail_tools["search_trains"].invoke(
            {"source": "MKDL", "destination": "MKBM", "date": "2026-11-01"}
        )
        rail_tools["get_fare"].invoke(
            {"train_no": "MK101", "travel_class": "3A", "date": "2026-11-01"}
        )
        rail_tools["check_availability"].invoke(
            {"train_no": "MK101", "travel_class": "3A", "date": "2026-11-02"}
        )
        rail_tools["get_pnr_status"].invoke({"pnr": "PNR0000001"})
        rail_tools["list_passengers"].invoke({})

        assert upi.dump_state() == upi_seed
        assert railway.dump_state() == rail_seed
    finally:
        upi.dispose()
        railway.dispose()
