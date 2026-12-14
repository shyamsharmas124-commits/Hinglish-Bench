"""Tests for all 7 Railway tools: success, errors, WL/refund rules, replay, and read-only."""

from __future__ import annotations

from pathlib import Path

from langchain_core.tools import BaseTool

from hinglish_bench.services.base import IdempotencyKeyConflictError, InvalidDateError
from hinglish_bench.services.railway.db import RailwayService
from hinglish_bench.services.railway.tools import (
    AlreadyCancelledError,
    BookTicketResult,
    CancelTicketResult,
    CheckAvailabilityResult,
    GetFareResult,
    GetPnrStatusResult,
    InvalidPassengersError,
    InvalidStationError,
    InvalidTravelClassError,
    ListPassengersResult,
    ScheduleNotFoundError,
    SearchTrainsResult,
    SoldOutError,
    UnknownPassengerError,
    UnknownPnrError,
    UnknownTrainError,
)


def _tools_by_name(service: RailwayService) -> dict[str, BaseTool]:
    return {t.name: t for t in service.get_tools()}


def test_railway_read_tools_success_errors_and_no_db_writes(tmp_path: Path) -> None:
    """Every Railway read tool succeeds, returns typed errors, and leaves state identical."""
    service = RailwayService(db_path=tmp_path / "railway.sqlite")
    try:
        service.reset_from_seed(Path("data/seeds/railway_default.json"))
        seed_state = service.dump_state()
        tools = _tools_by_name(service)

        # search_trains success & errors
        found = tools["search_trains"].invoke(
            {"source": "MKDL", "destination": "MKBM", "date": "2026-11-01", "travel_class": "3A"}
        )
        assert isinstance(found, SearchTrainsResult)
        assert {t.train_no for t in found.trains} == {"MK101", "MK103"}

        bad_station = tools["search_trains"].invoke(
            {"source": "BAD", "destination": "MKBM", "date": "2026-11-01"}
        )
        assert isinstance(bad_station, InvalidStationError)
        assert "valid_values" in bad_station.details
        assert "MKDL = Delhi Junction (Delhi)" in bad_station.details["valid_values"]
        assert "MKJP = Jaipur Central (Jaipur)" in bad_station.details["valid_values"]
        assert len(bad_station.details["valid_values"]) == 6

        bad_class = tools["search_trains"].invoke(
            {
                "source": "MKDL",
                "destination": "MKBM",
                "date": "2026-11-01",
                "travel_class": "1A",
            }
        )
        assert isinstance(bad_class, InvalidTravelClassError)
        assert bad_class.details["valid_values"] == ["SL", "3A", "2A"]
        assert isinstance(
            tools["search_trains"].invoke(
                {"source": "MKDL", "destination": "MKBM", "date": "01-11-2026"}
            ),
            InvalidDateError,
        )

        # get_fare success & errors
        fare = tools["get_fare"].invoke(
            {"train_no": "MK101", "travel_class": "3A", "date": "2026-11-01"}
        )
        assert isinstance(fare, GetFareResult)
        assert fare.fare_paise == 175_000
        assert isinstance(
            tools["get_fare"].invoke(
                {"train_no": "NOPE", "travel_class": "3A", "date": "2026-11-01"}
            ),
            UnknownTrainError,
        )
        bad_fare_class = tools["get_fare"].invoke(
            {"train_no": "MK101", "travel_class": "EC", "date": "2026-11-01"}
        )
        assert isinstance(bad_fare_class, InvalidTravelClassError)
        assert bad_fare_class.details["valid_values"] == ["SL", "3A", "2A"]
        assert isinstance(
            tools["get_fare"].invoke(
                {"train_no": "MK101", "travel_class": "3A", "date": "2026-12-30"}
            ),
            ScheduleNotFoundError,
        )

        # check_availability success & errors
        avail = tools["check_availability"].invoke(
            {"train_no": "MK101", "travel_class": "3A", "date": "2026-11-02"}
        )
        assert isinstance(avail, CheckAvailabilityResult)
        assert avail.status == "SOLD_OUT"
        assert avail.seats_available == 0
        assert isinstance(
            tools["check_availability"].invoke(
                {"train_no": "NOPE", "travel_class": "3A", "date": "2026-11-02"}
            ),
            UnknownTrainError,
        )

        # get_pnr_status success & error
        pnr = tools["get_pnr_status"].invoke({"pnr": "PNR0000001"})
        assert isinstance(pnr, GetPnrStatusResult)
        assert pnr.status == "confirmed"
        assert isinstance(tools["get_pnr_status"].invoke({"pnr": "PNR9999999"}), UnknownPnrError)

        # list_passengers success
        pax = tools["list_passengers"].invoke({})
        assert isinstance(pax, ListPassengersResult)
        assert len(pax.passengers) == 6

        assert service.dump_state() == seed_state
    finally:
        service.dispose()


def test_book_ticket_confirmed_wl_errors_and_replay(tmp_path: Path) -> None:
    """book_ticket handles confirmed seats, WL booking, SoldOut/validation errors, and replay."""
    service = RailwayService(db_path=tmp_path / "railway.sqlite")
    try:
        service.reset_from_seed(Path("data/seeds/railway_default.json"))
        tools = _tools_by_name(service)
        book = tools["book_ticket"]

        # Typed error cases
        assert isinstance(
            book.invoke(
                {
                    "train_no": "NOPE",
                    "travel_class": "3A",
                    "date": "2026-11-01",
                    "passenger_ids": ["PAX-001"],
                }
            ),
            UnknownTrainError,
        )
        assert isinstance(
            book.invoke(
                {
                    "train_no": "MK101",
                    "travel_class": "1A",
                    "date": "2026-11-01",
                    "passenger_ids": ["PAX-001"],
                }
            ),
            InvalidTravelClassError,
        )
        assert isinstance(
            book.invoke(
                {
                    "train_no": "MK101",
                    "travel_class": "3A",
                    "date": "bad-date",
                    "passenger_ids": ["PAX-001"],
                }
            ),
            InvalidDateError,
        )
        assert isinstance(
            book.invoke(
                {
                    "train_no": "MK101",
                    "travel_class": "3A",
                    "date": "2026-11-01",
                    "passenger_ids": [],
                }
            ),
            InvalidPassengersError,
        )
        assert isinstance(
            book.invoke(
                {
                    "train_no": "MK101",
                    "travel_class": "3A",
                    "date": "2026-11-01",
                    "passenger_ids": ["PAX-001", "PAX-001"],
                }
            ),
            InvalidPassengersError,
        )
        assert isinstance(
            book.invoke(
                {
                    "train_no": "MK101",
                    "travel_class": "3A",
                    "date": "2026-11-01",
                    "passenger_ids": ["PAX-999"],
                }
            ),
            UnknownPassengerError,
        )
        assert isinstance(
            book.invoke(
                {
                    "train_no": "MK101",
                    "travel_class": "3A",
                    "date": "2026-11-02",
                    "passenger_ids": ["PAX-001"],
                }
            ),
            SoldOutError,
        )

        # Confirmed booking decrements seats and replays cleanly
        confirmed = book.invoke(
            {
                "train_no": "MK101",
                "travel_class": "3A",
                "date": "2026-11-01",
                "passenger_ids": ["PAX-001", "PAX-002"],
                "idempotency_key": "bk-1",
            }
        )
        assert isinstance(confirmed, BookTicketResult)
        assert confirmed.status == "confirmed"
        assert confirmed.waitlist_position is None
        assert confirmed.total_fare_paise == 350_000
        assert confirmed.replayed is False

        avail_after = tools["check_availability"].invoke(
            {"train_no": "MK101", "travel_class": "3A", "date": "2026-11-01"}
        )
        assert isinstance(avail_after, CheckAvailabilityResult)
        assert avail_after.seats_available == 8

        replay = book.invoke(
            {
                "train_no": "MK101",
                "travel_class": "3A",
                "date": "2026-11-01",
                "passenger_ids": ["PAX-001", "PAX-002"],
                "idempotency_key": "bk-1",
            }
        )
        assert isinstance(replay, BookTicketResult)
        assert replay.replayed is True
        assert replay.pnr == confirmed.pnr

        avail_after_replay = tools["check_availability"].invoke(
            {"train_no": "MK101", "travel_class": "3A", "date": "2026-11-01"}
        )
        assert isinstance(avail_after_replay, CheckAvailabilityResult)
        assert avail_after_replay.seats_available == 8

        conflict = book.invoke(
            {
                "train_no": "MK101",
                "travel_class": "2A",
                "date": "2026-11-01",
                "passenger_ids": ["PAX-001"],
                "idempotency_key": "bk-1",
            }
        )
        assert isinstance(conflict, IdempotencyKeyConflictError)

        # WL status books a waitlisted ticket instead of erroring
        wl_book = book.invoke(
            {
                "train_no": "MK202",
                "travel_class": "3A",
                "date": "2026-11-03",
                "passenger_ids": ["PAX-003"],
                "idempotency_key": "bk-wl-1",
            }
        )
        assert isinstance(wl_book, BookTicketResult)
        assert wl_book.status == "WL"
        assert wl_book.waitlist_position == 10
    finally:
        service.dispose()


def test_cancel_ticket_refund_rules_already_cancelled_and_replay(tmp_path: Path) -> None:
    """cancel_ticket applies >24h full / <=24h 50% refund, AlreadyCancelled, and replay."""
    service = RailwayService(db_path=tmp_path / "railway.sqlite")
    try:
        service.reset_from_seed(Path("data/seeds/railway_default.json"))
        tools = _tools_by_name(service)
        cancel = tools["cancel_ticket"]
        book = tools["book_ticket"]

        assert isinstance(cancel.invoke({"pnr": "PNR0000404"}), UnknownPnrError)

        # PNR0000001: MK103 on 2026-11-02 at 14:00 vs frozen 2026-11-01T10:00 (28h > 24h) -> 100%
        full_cancel = cancel.invoke({"pnr": "PNR0000001", "idempotency_key": "can-1"})
        assert isinstance(full_cancel, CancelTicketResult)
        assert full_cancel.refund_paise == 158_000
        assert full_cancel.replayed is False

        # Replay with same idempotency_key returns original result with replayed=True
        replay_cancel = cancel.invoke({"pnr": "PNR0000001", "idempotency_key": "can-1"})
        assert isinstance(replay_cancel, CancelTicketResult)
        assert replay_cancel.replayed is True
        assert replay_cancel.refund_paise == 158_000

        # Second cancel with a DIFFERENT idempotency key returns AlreadyCancelledError
        second_cancel = cancel.invoke({"pnr": "PNR0000001", "idempotency_key": "can-2"})
        assert isinstance(second_cancel, AlreadyCancelledError)

        # Conflict on reusing can-1 for another PNR
        conflict = cancel.invoke({"pnr": "PNR0000002", "idempotency_key": "can-1"})
        assert isinstance(conflict, IdempotencyKeyConflictError)

        # Book MK101 2A on 2026-11-02 at 06:00 -> 20h from frozen 2026-11-01T10:00 (<= 24h) -> 50%
        near_book = book.invoke(
            {
                "train_no": "MK101",
                "travel_class": "2A",
                "date": "2026-11-02",
                "passenger_ids": ["PAX-001"],
            }
        )
        assert isinstance(near_book, BookTicketResult)
        half_cancel = cancel.invoke({"pnr": near_book.pnr})
        assert isinstance(half_cancel, CancelTicketResult)
        assert half_cancel.refund_paise == near_book.total_fare_paise // 2
    finally:
        service.dispose()
