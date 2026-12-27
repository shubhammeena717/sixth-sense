from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    inspect,
    text,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from src.features import SENSOR_COLS

Base = declarative_base()


def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Run(Base):
    __tablename__ = "runs"

    run_id = Column(String(64), primary_key=True)
    source = Column(String(32), nullable=False, default="replay")
    status = Column(String(16), nullable=False, default="active")
    started_at = Column(DateTime, nullable=False, default=_utcnow)
    ended_at = Column(DateTime, nullable=True)


reading_attrs = {
    "__tablename__": "readings",
    "id": Column(Integer, primary_key=True, autoincrement=True),
    "run_id": Column(String(64), nullable=False, index=True, default="legacy"),
    "timestamp": Column(DateTime, nullable=False, index=True),
    "ingested_at": Column(DateTime, nullable=False, default=_utcnow),
    "__table_args__": (
        UniqueConstraint("run_id", "timestamp", name="uq_readings_run_ts"),
        Index("ix_readings_run_ts", "run_id", "timestamp"),
    ),
}
for _col in SENSOR_COLS:
    reading_attrs[_col] = Column(Float, nullable=True)

Reading = type("Reading", (Base,), reading_attrs)


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(64), nullable=False, index=True, default="legacy")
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
        Index("ix_predictions_run_sensor_ts", "run_id", "sensor", "timestamp"),
    )


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(64), nullable=False, index=True, default="legacy")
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
        Index("ix_alerts_run_sensor_started", "run_id", "sensor", "started_at"),
    )


def make_engine(dsn):
    return create_engine(dsn, pool_pre_ping=True, future=True)


def make_session_factory(engine):
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def create_tables(engine):
    Base.metadata.create_all(engine)
    if engine.dialect.name != "mysql":
        return

    ins = inspect(engine)
    with engine.begin() as conn:
        for table_name in ("readings", "predictions", "alerts"):
            cols = {c["name"] for c in ins.get_columns(table_name)}
            if "run_id" not in cols:
                conn.execute(
                    text(
                        f"ALTER TABLE {table_name} "
                        "ADD COLUMN run_id VARCHAR(64) NOT NULL DEFAULT 'legacy'"
                    )
                )

        ins = inspect(engine)
        r_idx = {idx["name"]: idx for idx in ins.get_indexes("readings")}
        if "ix_readings_timestamp" in r_idx and r_idx["ix_readings_timestamp"].get("unique"):
            conn.execute(text("ALTER TABLE readings DROP INDEX ix_readings_timestamp"))
            conn.execute(text("CREATE INDEX ix_readings_timestamp ON readings (timestamp)"))
        if "ix_readings_run_id" not in r_idx:
            conn.execute(text("CREATE INDEX ix_readings_run_id ON readings (run_id)"))
        if "ix_readings_run_ts" not in r_idx:
            conn.execute(text("CREATE INDEX ix_readings_run_ts ON readings (run_id, timestamp)"))

        r_uq = {uq["name"] for uq in ins.get_unique_constraints("readings")}
        if "uq_readings_run_ts" not in r_uq:
            conn.execute(
                text(
                    "ALTER TABLE readings "
                    "ADD CONSTRAINT uq_readings_run_ts UNIQUE (run_id, timestamp)"
                )
            )

        p_idx = {idx["name"] for idx in ins.get_indexes("predictions")}
        if "ix_predictions_run_sensor_ts" not in p_idx:
            conn.execute(
                text(
                    "CREATE INDEX ix_predictions_run_sensor_ts "
                    "ON predictions (run_id, sensor, timestamp)"
                )
            )

        a_idx = {idx["name"] for idx in ins.get_indexes("alerts")}
        if "ix_alerts_run_sensor_started" not in a_idx:
            conn.execute(
                text(
                    "CREATE INDEX ix_alerts_run_sensor_started "
                    "ON alerts (run_id, sensor, started_at)"
                )
            )

        has_legacy = conn.execute(
            text("SELECT 1 FROM readings WHERE run_id = 'legacy' LIMIT 1")
        ).first()
        if has_legacy:
            conn.execute(
                text(
                    "INSERT IGNORE INTO runs (run_id, source, status, started_at, ended_at) "
                    "VALUES ('legacy', 'legacy', 'ended', :now, :now)"
                ),
                {"now": _utcnow()},
            )
