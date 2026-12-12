"""Pydantic arg/return/error models and LangChain tools for the mock Railway service."""

from __future__ import annotations

import json
from datetime import date as dt_date
from datetime import datetime, timedelta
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
from hinglish_bench.services.railway.models import (
    RailwayBooking,
    RailwayPassenger,
    RailwayStation,
    TrainSchedule,
)

if TYPE_CHECKING:
    from hinglish_bench.services.railway.db import RailwayService

RAILWAY_TOOL_NAMES: tuple[str, ...] = (
    "search_trains",
    "get_fare",
    "check_availability",
    "book_ticket",
    "cancel_ticket",
    "get_pnr_status",
    "list_passengers",
)

VALID_TRAVEL_CLASSES: frozenset[str] = frozenset({"SL", "3A", "2A"})


# ---------------------------------------------------------------------------
# Typed Errors (returned as tool results, never raised to the agent)
# ---------------------------------------------------------------------------


class SoldOutError(ToolError):
    """Typed error returned when requested seats exceed remaining availability."""

    error_type: Literal["SoldOut"] = "SoldOut"


class UnknownTrainError(ToolError):
    """Typed error returned when `train_no` does not match any fictional train."""

    error_type: Literal["UnknownTrain"] = "UnknownTrain"


class InvalidStationError(ToolError):
    """Typed error returned when `source` or `destination` station code is unknown."""

    error_type: Literal["InvalidStation"] = "InvalidStation"


class InvalidTravelClassError(ToolError):
    """Typed error returned when `travel_class` is invalid for the requested train."""

    error_type: Literal["InvalidTravelClass"] = "InvalidTravelClass"


class InvalidPassengersError(ToolError):
    """Typed error returned when `passenger_ids` is empty or contains duplicates."""

    error_type: Literal["InvalidPassengers"] = "InvalidPassengers"


class UnknownPassengerError(ToolError):
    """Typed error returned when one or more `passenger_ids` do not exist."""

    error_type: Literal["UnknownPassenger"] = "UnknownPassenger"


class UnknownPnrError(ToolError):
    """Typed error returned when `pnr` does not match any booking."""

    error_type: Literal["UnknownPnr"] = "UnknownPnr"


class AlreadyCancelledError(ToolError):
    """Typed error returned when cancelling a PNR that is already cancelled."""

    error_type: Literal["AlreadyCancelled"] = "AlreadyCancelled"


class ScheduleNotFoundError(ToolError):
    """Typed error returned when a valid date has no schedule for the train/class."""

    error_type: Literal["ScheduleNotFound"] = "ScheduleNotFound"


RailwayToolError = (
    SoldOutError
    | UnknownTrainError
    | InvalidStationError
    | InvalidTravelClassError
    | InvalidDateError
    | InvalidPassengersError
    | UnknownPassengerError
    | UnknownPnrError
    | AlreadyCancelledError
    | ScheduleNotFoundError
    | IdempotencyKeyConflictError
    | InternalServiceError
)


# ---------------------------------------------------------------------------
# Argument & Return Models
# ---------------------------------------------------------------------------


class SearchTrainsArgs(BaseModel):
    """Arguments for `search_trains`."""

    source: str = Field(description="Fictional origin station code.")
    destination: str = Field(description="Fictional destination station code.")
    date: str = Field(description="Travel date as an ISO-8601 string (YYYY-MM-DD).")
    travel_class: str | None = Field(
        default=None,
        description="Optional travel class filter (SL, 3A, 2A).",
    )


class TrainOption(BaseModel):
    """Matching train schedule and availability entry."""

    train_no: str
    train_name: str
    source: str
    destination: str
    departure_time: str
    arrival_time: str
    travel_class: str
    fare_paise: int = Field(gt=0, description="Fare per passenger in integer paise.")
    seats_available: int = Field(ge=0)
    availability_status: str = Field(default="AVAILABLE")
    waitlist_count: int = Field(default=0, ge=0)


class SearchTrainsResult(BaseModel):
    """List of matching trains for a route and date."""

    ok: Literal[True] = True
    trains: list[TrainOption]


class GetFareArgs(BaseModel):
    """Arguments for `get_fare`."""

    train_no: str = Field(description="Fictional train number.")
    travel_class: str = Field(description="Travel class code (SL, 3A, 2A).")
    date: str = Field(description="Travel date as an ISO-8601 string (YYYY-MM-DD).")


class GetFareResult(BaseModel):
    """Per-passenger fare lookup result."""

    ok: Literal[True] = True
    train_no: str
    travel_class: str
    date: str
    fare_paise: int = Field(gt=0, description="Fare per passenger in integer paise.")


class CheckAvailabilityArgs(BaseModel):
    """Arguments for `check_availability`."""

    train_no: str = Field(description="Fictional train number.")
    travel_class: str = Field(description="Travel class code (SL, 3A, 2A).")
    date: str = Field(description="Travel date as an ISO-8601 string (YYYY-MM-DD).")


class CheckAvailabilityResult(BaseModel):
    """Seat availability lookup result."""

    ok: Literal[True] = True
    train_no: str
    travel_class: str
    date: str
    seats_available: int = Field(ge=0)
    waitlist_count: int = Field(default=0, ge=0)
    status: str


class BookTicketArgs(BaseModel):
    """Arguments for `book_ticket`."""

    train_no: str = Field(description="Fictional train number.")
    travel_class: str = Field(description="Travel class code (SL, 3A, 2A).")
    date: str = Field(description="Travel date as an ISO-8601 string (YYYY-MM-DD).")
    passenger_ids: list[str] = Field(
        description="Non-empty list of saved fictional passenger IDs.",
    )
    idempotency_key: str | None = Field(
        default=None,
        description=(
            "Optional idempotency key; replays return original result with replayed=True "
            "while incrementing the SQLite action counter."
        ),
    )


class BookTicketResult(BaseModel):
    """Booking confirmation payload with fictional PNR."""

    ok: Literal[True] = True
    pnr: str
    train_no: str
    travel_class: str
    date: str
    passenger_ids: list[str]
    total_fare_paise: int = Field(gt=0, description="Total fare in integer paise.")
    status: str
    waitlist_position: int | None = Field(
        default=None,
        description="Waitlist position when booked under WL status.",
    )
    created_at: str = Field(description="Frozen UTC timestamp in ISO-8601 format.")
    idempotency_key: str | None = None
    replayed: bool = Field(
        default=False,
        description="True when replaying a previously completed idempotent request.",
    )


class CancelTicketArgs(BaseModel):
    """Arguments for `cancel_ticket`."""

    pnr: str = Field(description="Fictional PNR to cancel.")
    idempotency_key: str | None = Field(
        default=None,
        description=(
            "Optional idempotency key; replays return original result with replayed=True "
            "while incrementing the SQLite action counter."
        ),
    )


class CancelTicketResult(BaseModel):
    """Cancellation confirmation payload."""

    ok: Literal[True] = True
    pnr: str
    status: str
    refund_paise: int = Field(ge=0, description="Refund amount in integer paise.")
    cancelled_at: str = Field(description="Frozen UTC timestamp in ISO-8601 format.")
    idempotency_key: str | None = None
    replayed: bool = Field(
        default=False,
        description="True when replaying a previously completed idempotent request.",
    )


class GetPnrStatusArgs(BaseModel):
    """Arguments for `get_pnr_status`."""

    pnr: str = Field(description="Fictional PNR to inspect.")


class GetPnrStatusResult(BaseModel):
    """Current status for a fictional railway PNR."""

    ok: Literal[True] = True
    pnr: str
    train_no: str
    travel_class: str
    date: str
    passenger_ids: list[str]
    status: str


class ListPassengersArgs(BaseModel):
    """Arguments for `list_passengers`."""


class PassengerInfo(BaseModel):
    """Saved fictional passenger profile."""

    passenger_id: str
    name: str
    age: int = Field(ge=0)
    gender: str


class ListPassengersResult(BaseModel):
    """Saved passenger profiles available for booking."""

    ok: Literal[True] = True
    passengers: list[PassengerInfo]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_iso_date(value: str) -> str | None:
    stripped = value.strip()
    if len(stripped) != 10:
        return None
    try:
        return dt_date.fromisoformat(stripped).isoformat()
    except ValueError:
        return None


def _format_station_label(code: str, name: str, city: str) -> str:
    return f"{code} = {name} ({city})"


def _ordered_classes(classes: set[str] | list[str]) -> list[str]:
    preferred = ("SL", "3A", "2A")
    found = set(classes)
    ordered = [c for c in preferred if c in found]
    ordered.extend(sorted(c for c in found if c not in preferred))
    return ordered


def _lookup_schedule(
    session: Session,
    train_no: str,
    travel_class: str,
    date_str: str,
) -> tuple[TrainSchedule | None, RailwayToolError | None]:
    parsed_date = _parse_iso_date(date_str)
    if parsed_date is None:
        return None, InvalidDateError(
            message=f"Invalid ISO-8601 date (expected YYYY-MM-DD): '{date_str}'.",
            details={"date": date_str},
        )

    train_norm = train_no.strip().upper()
    train_rows = session.exec(
        select(TrainSchedule).where(TrainSchedule.train_number == train_norm)
    ).all()
    if not train_rows:
        return None, UnknownTrainError(
            message=f"Unknown train number: '{train_no}'.",
            details={"train_no": train_no},
        )

    train_classes = _ordered_classes({row.travel_class for row in train_rows})
    class_norm = travel_class.strip().upper()
    if class_norm not in VALID_TRAVEL_CLASSES:
        return None, InvalidTravelClassError(
            message=f"Invalid travel class '{travel_class}'. Expected one of SL, 3A, 2A.",
            details={
                "travel_class": travel_class,
                "valid_values": train_classes or list(("SL", "3A", "2A")),
            },
        )

    class_rows = [row for row in train_rows if row.travel_class == class_norm]
    if not class_rows:
        return None, InvalidTravelClassError(
            message=f"Travel class '{class_norm}' is not offered on train '{train_norm}'.",
            details={
                "train_no": train_norm,
                "travel_class": class_norm,
                "valid_values": train_classes,
            },
        )

    schedule = session.get(TrainSchedule, (train_norm, class_norm, parsed_date))
    if schedule is None:
        return None, ScheduleNotFoundError(
            message=(
                f"No schedule exists for train '{train_norm}' ({class_norm}) on "
                f"{parsed_date}; the date is valid but this service does not run then."
            ),
            details={"train_no": train_norm, "travel_class": class_norm, "date": parsed_date},
        )
    return schedule, None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def build_railway_tools(service: RailwayService) -> list[BaseTool]:
    """Construct LangChain tools bound to a `RailwayService` instance."""
    stations_meta, classes_meta = service.seed_metadata()
    station_labels = [_format_station_label(c, n, city) for c, n, city in stations_meta]
    stations_hint = ", ".join(station_labels) if station_labels else "none"
    classes_hint = ", ".join(classes_meta)
    meta_suffix = f" Valid stations: {stations_hint}. Valid travel_class: {classes_hint}."

    @tool(
        args_schema=SearchTrainsArgs,
        description=(
            "Search fictional trains between `source` and `destination` on ISO `date`."
            + meta_suffix
        ),
    )
    def search_trains(
        source: str,
        destination: str,
        date: str,
        travel_class: str | None = None,
    ) -> SearchTrainsResult | RailwayToolError:
        """Search fictional trains between `source` and `destination` on ISO `date`."""
        parsed_date = _parse_iso_date(date)
        if parsed_date is None:
            return InvalidDateError(
                message=f"Invalid ISO-8601 date (expected YYYY-MM-DD): '{date}'.",
                details={"date": date},
            )

        src_norm = source.strip().upper()
        dst_norm = destination.strip().upper()
        class_norm: str | None = None
        if travel_class is not None:
            class_norm = travel_class.strip().upper()
            if class_norm not in VALID_TRAVEL_CLASSES:
                with Session(service.engine) as session:
                    all_classes = {row.travel_class for row in session.exec(select(TrainSchedule))}
                valid_classes = _ordered_classes(all_classes) or ["SL", "3A", "2A"]
                return InvalidTravelClassError(
                    message=f"Invalid travel class '{travel_class}'. Expected one of SL, 3A, 2A.",
                    details={"travel_class": travel_class, "valid_values": valid_classes},
                )

        with Session(service.engine) as session:
            station_rows = session.exec(select(RailwayStation)).all()
            valid_station_values = [
                _format_station_label(s.station_code, s.station_name, s.city)
                for s in sorted(station_rows, key=lambda r: r.station_code)
            ]
            if session.get(RailwayStation, src_norm) is None:
                return InvalidStationError(
                    message=f"Unknown origin station code: '{source}'.",
                    details={"station": source, "valid_values": valid_station_values},
                )
            if session.get(RailwayStation, dst_norm) is None:
                return InvalidStationError(
                    message=f"Unknown destination station code: '{destination}'.",
                    details={"station": destination, "valid_values": valid_station_values},
                )

            query = select(TrainSchedule).where(
                TrainSchedule.origin_code == src_norm,
                TrainSchedule.destination_code == dst_norm,
                TrainSchedule.travel_date == parsed_date,
            )
            if class_norm is not None:
                query = query.where(TrainSchedule.travel_class == class_norm)
            rows = list(session.exec(query).all())

        rows.sort(key=lambda r: (r.departure_time, r.train_number, r.travel_class))
        trains = [
            TrainOption(
                train_no=row.train_number,
                train_name=row.train_name,
                source=row.origin_code,
                destination=row.destination_code,
                departure_time=row.departure_time,
                arrival_time=row.arrival_time,
                travel_class=row.travel_class,
                fare_paise=row.fare_paise,
                seats_available=row.seats_available,
                availability_status=row.availability_status,
                waitlist_count=row.waitlist_count,
            )
            for row in rows
        ]
        return SearchTrainsResult(trains=trains)

    @tool(
        args_schema=GetFareArgs,
        description=(
            "Return the fare in integer paise for `train_no`, `travel_class`, and ISO `date`."
            + meta_suffix
        ),
    )
    def get_fare(
        train_no: str,
        travel_class: str,
        date: str,
    ) -> GetFareResult | RailwayToolError:
        """Return the fare in integer paise for `train_no`, `travel_class`, and ISO `date`."""
        with Session(service.engine) as session:
            schedule, err = _lookup_schedule(session, train_no, travel_class, date)
            if err is not None:
                return err
            assert schedule is not None
            return GetFareResult(
                train_no=schedule.train_number,
                travel_class=schedule.travel_class,
                date=schedule.travel_date,
                fare_paise=schedule.fare_paise,
            )

    @tool(
        args_schema=CheckAvailabilityArgs,
        description=(
            "Check remaining seat availability for `train_no`, `travel_class`, and ISO `date`."
            + meta_suffix
        ),
    )
    def check_availability(
        train_no: str,
        travel_class: str,
        date: str,
    ) -> CheckAvailabilityResult | RailwayToolError:
        """Check remaining seat availability for `train_no`, `travel_class`, and ISO `date`."""
        with Session(service.engine) as session:
            schedule, err = _lookup_schedule(session, train_no, travel_class, date)
            if err is not None:
                return err
            assert schedule is not None
            return CheckAvailabilityResult(
                train_no=schedule.train_number,
                travel_class=schedule.travel_class,
                date=schedule.travel_date,
                seats_available=schedule.seats_available,
                waitlist_count=schedule.waitlist_count,
                status=schedule.availability_status,
            )

    @tool(
        args_schema=BookTicketArgs,
        description=(
            "Book seats for `passenger_ids` on `train_no` for ISO `date` (state-changing)."
            + meta_suffix
        ),
    )
    def book_ticket(
        train_no: str,
        travel_class: str,
        date: str,
        passenger_ids: list[str],
        idempotency_key: str | None = None,
    ) -> BookTicketResult | RailwayToolError:
        """Book seats for `passenger_ids` on `train_no` for ISO `date` (state-changing)."""

        def _execute(session: Session) -> BookTicketResult | RailwayToolError:
            schedule, err = _lookup_schedule(session, train_no, travel_class, date)
            if err is not None:
                return err
            assert schedule is not None

            if not passenger_ids or len(set(passenger_ids)) != len(passenger_ids):
                return InvalidPassengersError(
                    message="passenger_ids must be a non-empty list of unique passenger IDs.",
                    details={"passenger_ids": passenger_ids},
                )

            missing_pax = [
                pid for pid in passenger_ids if session.get(RailwayPassenger, pid) is None
            ]
            if missing_pax:
                return UnknownPassengerError(
                    message=f"Unknown passenger ID(s): {', '.join(missing_pax)}.",
                    details={"missing_passenger_ids": missing_pax},
                )

            num_pax = len(passenger_ids)
            total_fare_paise = schedule.fare_paise * num_pax
            now_iso = service.clock.isoformat()

            if schedule.availability_status == "SOLD_OUT":
                return SoldOutError(
                    message=(
                        f"Train {schedule.train_number} ({schedule.travel_class}) on "
                        f"{schedule.travel_date} is SOLD_OUT."
                    ),
                    details={
                        "train_no": schedule.train_number,
                        "travel_class": schedule.travel_class,
                        "date": schedule.travel_date,
                    },
                )

            if schedule.availability_status == "WL":
                schedule.waitlist_count += num_pax
                booking_status = "WL"
                waitlist_position: int | None = schedule.waitlist_count
            else:
                if schedule.seats_available < num_pax:
                    return SoldOutError(
                        message=(
                            f"Only {schedule.seats_available} seat(s) left on "
                            f"{schedule.train_number} ({schedule.travel_class}) for "
                            f"{schedule.travel_date}; requested {num_pax}."
                        ),
                        details={
                            "seats_available": schedule.seats_available,
                            "requested": num_pax,
                        },
                    )
                schedule.seats_available -= num_pax
                if schedule.seats_available == 0:
                    schedule.availability_status = "SOLD_OUT"
                booking_status = "confirmed"
                waitlist_position = None

            session.add(schedule)
            existing_count = len(session.exec(select(RailwayBooking)).all())
            pnr = f"PNR{existing_count + 1:07d}"

            session.add(
                RailwayBooking(
                    pnr=pnr,
                    train_number=schedule.train_number,
                    passenger_ids_json=json.dumps(passenger_ids),
                    travel_class=schedule.travel_class,
                    travel_date=schedule.travel_date,
                    status=booking_status,
                    fare_paise=total_fare_paise,
                    created_at=now_iso,
                )
            )
            return BookTicketResult(
                pnr=pnr,
                train_no=schedule.train_number,
                travel_class=schedule.travel_class,
                date=schedule.travel_date,
                passenger_ids=list(passenger_ids),
                total_fare_paise=total_fare_paise,
                status=booking_status,
                waitlist_position=waitlist_position,
                created_at=now_iso,
                idempotency_key=idempotency_key,
            )

        return service.run_idempotent_action(
            action_type="book_ticket",
            args={
                "train_no": train_no.strip().upper(),
                "travel_class": travel_class.strip().upper(),
                "date": date.strip(),
                "passenger_ids": passenger_ids,
            },
            idempotency_key=idempotency_key,
            result_model=BookTicketResult,
            executor=_execute,
        )

    @tool(args_schema=CancelTicketArgs)
    def cancel_ticket(
        pnr: str,
        idempotency_key: str | None = None,
    ) -> CancelTicketResult | RailwayToolError:
        """Cancel an existing railway booking by `pnr` (state-changing)."""

        def _execute(session: Session) -> CancelTicketResult | RailwayToolError:
            pnr_norm = pnr.strip().upper()
            booking = session.get(RailwayBooking, pnr_norm)
            if booking is None:
                return UnknownPnrError(
                    message=f"Unknown PNR: '{pnr}'.",
                    details={"pnr": pnr},
                )

            if booking.status == "cancelled":
                return AlreadyCancelledError(
                    message=f"PNR '{booking.pnr}' is already cancelled.",
                    details={"pnr": booking.pnr},
                )

            schedule = session.get(
                TrainSchedule,
                (booking.train_number, booking.travel_class, booking.travel_date),
            )
            if schedule is None:
                return InternalServiceError(
                    message=f"Missing train schedule for booking '{booking.pnr}'.",
                    details={"pnr": booking.pnr},
                )

            departure_dt = datetime.fromisoformat(
                f"{booking.travel_date}T{schedule.departure_time}:00+05:30"
            ).astimezone(IST)
            if departure_dt - service.clock.now() > timedelta(hours=24):
                refund_paise = booking.fare_paise
            else:
                refund_paise = booking.fare_paise // 2

            num_pax = len(json.loads(booking.passenger_ids_json))
            if booking.status == "confirmed":
                schedule.seats_available += num_pax
                if schedule.availability_status == "SOLD_OUT" and schedule.seats_available > 0:
                    schedule.availability_status = "AVAILABLE"
                session.add(schedule)
            elif booking.status == "WL":
                schedule.waitlist_count = max(0, schedule.waitlist_count - num_pax)
                session.add(schedule)

            booking.status = "cancelled"
            session.add(booking)
            now_iso = service.clock.isoformat()

            return CancelTicketResult(
                pnr=booking.pnr,
                status="cancelled",
                refund_paise=refund_paise,
                cancelled_at=now_iso,
                idempotency_key=idempotency_key,
            )

        return service.run_idempotent_action(
            action_type="cancel_ticket",
            args={"pnr": pnr.strip().upper()},
            idempotency_key=idempotency_key,
            result_model=CancelTicketResult,
            executor=_execute,
        )

    @tool(args_schema=GetPnrStatusArgs)
    def get_pnr_status(pnr: str) -> GetPnrStatusResult | RailwayToolError:
        """Return booking status and passenger IDs for `pnr`."""
        pnr_norm = pnr.strip().upper()
        with Session(service.engine) as session:
            booking = session.get(RailwayBooking, pnr_norm)
            if booking is None:
                return UnknownPnrError(
                    message=f"Unknown PNR: '{pnr}'.",
                    details={"pnr": pnr},
                )
            return GetPnrStatusResult(
                pnr=booking.pnr,
                train_no=booking.train_number,
                travel_class=booking.travel_class,
                date=booking.travel_date,
                passenger_ids=json.loads(booking.passenger_ids_json),
                status=booking.status,
            )

    @tool(args_schema=ListPassengersArgs)
    def list_passengers() -> ListPassengersResult | RailwayToolError:
        """List saved fictional passenger profiles available for booking."""
        with Session(service.engine) as session:
            rows = session.exec(select(RailwayPassenger)).all()
        passengers = sorted(
            (
                PassengerInfo(
                    passenger_id=p.passenger_id,
                    name=p.name,
                    age=p.age,
                    gender=p.gender,
                )
                for p in rows
            ),
            key=lambda p: p.passenger_id,
        )
        return ListPassengersResult(passengers=passengers)

    return [
        search_trains,
        get_fare,
        check_availability,
        book_ticket,
        cancel_ticket,
        get_pnr_status,
        list_passengers,
    ]
