from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from src.features import SENSOR_COLS

Base = declarative_base()


def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


reading_attrs = {
    "__tablename__": "readings",
    "id": Column(Integer, primary_key=True, autoincrement=True),
    "timestamp": Column(DateTime, nullable=False, unique=True, index=True),
    "ingested_at": Column(DateTime, nullable=False, default=_utcnow),
}
for _col in SENSOR_COLS:
    reading_attrs[_col] = Column(Float, nullable=True)

Reading = type("Reading", (Base,), reading_attrs)


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    sensor = Column(String(16), nullable=False, index=True)
    probability = Column(Float, nullable=True)
    threshold_used = Column(Float, nullable=True)
    risk_level = Column(String(32), nullable=False)
    current_value = Column(Float, nullable=True)
    top_reasons_json = Column(Text, nullable=True)
    latency_ms = Column(Float, nullable=True)
    model_key = Column(String(64), nullable=False)
    created_at = Column(DateTime, nullable=False, default=_utcnow)

    __table_args__ = (
        Index("ix_predictions_sensor_ts", "sensor", "timestamp"),
    )


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    sensor = Column(String(16), nullable=False, index=True)
    alert_type = Column(String(32), nullable=False)
    started_at = Column(DateTime, nullable=False, index=True)
    last_seen_at = Column(DateTime, nullable=False)
    peak_probability = Column(Float, nullable=True)
    peak_value = Column(Float, nullable=True)
    trigger_threshold = Column(Float, nullable=True)
    tick_count = Column(Integer, nullable=False, default=1)
    top_reasons_json = Column(Text, nullable=True)
    model_key = Column(String(64), nullable=False)
    status = Column(String(16), nullable=False, default="active")

    __table_args__ = (
        Index("ix_alerts_sensor_started", "sensor", "started_at"),
    )


def make_engine(dsn):
    return create_engine(dsn, pool_pre_ping=True, future=True)


def make_session_factory(engine):
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def create_tables(engine):
    Base.metadata.create_all(engine)
