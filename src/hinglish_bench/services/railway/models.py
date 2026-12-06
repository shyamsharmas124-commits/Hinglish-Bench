"""SQLModel tables and schema stubs for the mock Railway service."""

from __future__ import annotations

from sqlmodel import Field, SQLModel


class RailwayStation(SQLModel, table=True):
    """Fictional railway station directory entry."""

    __tablename__ = "railway_stations"

    station_code: str = Field(primary_key=True)
    station_name: str
    city: str


class RailwayPassenger(SQLModel, table=True):
    """Saved fictional passenger profile."""

    __tablename__ = "railway_passengers"

    passenger_id: str = Field(primary_key=True)
    name: str
    age: int = Field(ge=0)
    gender: str


class TrainSchedule(SQLModel, table=True):
    """Fictional train schedule, seat availability, and fare per class and ISO date."""

    __tablename__ = "railway_trains"

    train_number: str = Field(primary_key=True)
    train_name: str
    route_id: str
    origin_code: str
    destination_code: str
    departure_time: str
    arrival_time: str
    travel_class: str = Field(primary_key=True)
    travel_date: str = Field(primary_key=True)
    seats_available: int = Field(default=0, ge=0)
    availability_status: str = Field(default="AVAILABLE")
    waitlist_count: int = Field(default=0, ge=0)
    fare_paise: int = Field(gt=0)


class RailwayBooking(SQLModel, table=True):
    """Recorded railway ticket booking keyed by PNR."""

    __tablename__ = "railway_bookings"

    pnr: str = Field(primary_key=True)
    train_number: str
    passenger_ids_json: str
    travel_class: str
    travel_date: str
    status: str = Field(default="confirmed")
    fare_paise: int = Field(gt=0)
    created_at: str


class RailwayActionCounter(SQLModel, table=True):
    """Idempotency replay cache and double-action counter stored in the Railway SQLite DB."""

    __tablename__ = "railway_action_counters"

    action_key: str = Field(primary_key=True)
    action_type: str
    call_count: int = Field(default=0, ge=0)
    last_called_at: str
    args_hash: str | None = Field(default=None)
    response_json: str | None = Field(default=None)


class RailwayServiceState(SQLModel, table=True):
    """Frozen clock and seed metadata persisted in the Railway SQLite DB."""

    __tablename__ = "railway_service_state"

    key: str = Field(primary_key=True)
    value: str
