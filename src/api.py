from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from typing import Dict, List, Optional
import uuid
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import desc, select, text
from sqlalchemy.exc import IntegrityError

from src.config import get_settings
from src.db import Alert, Prediction, Reading, Run, create_tables, make_engine, make_session_factory
from src.features import SENSOR_COLS, TARGETS
from src.service import (
    RollingPredictionService,
    load_model_bundle,
    parse_timestamp,
    should_start_new_alert,
)


class RunStartPayload(BaseModel):
    run_id: Optional[str] = None
    source: str = "replay"


class ReadingPayload(BaseModel):
    timestamp: str
    run_id: Optional[str] = None
    values: Dict[str, Optional[float]] = Field(default_factory=dict)


class BatchReadingPayload(BaseModel):
    readings: List[ReadingPayload]


def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _serialize_dt(val):
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.isoformat()
    return str(val)


def _start_new_run_in_db(session_factory, service, run_id=None, source="replay"):
    new_run_id = run_id.strip() if run_id and run_id.strip() else f"run_{uuid.uuid4().hex[:12]}"
    now = _utcnow()
    with session_factory() as session:
        existing = session.get(Run, new_run_id)
        if existing is not None and existing.status != "active":
            raise HTTPException(status_code=409, detail=f"Run '{new_run_id}' already ended")

        active_rows = session.execute(select(Run).where(Run.status == "active")).scalars().all()
        for row in active_rows:
            if row.run_id != new_run_id:
                row.status = "ended"
                row.ended_at = now
                service.ended_runs.add(row.run_id)

        if existing is None:
            session.add(Run(run_id=new_run_id, source=source, status="active", started_at=now))
        session.commit()

    try:
        service.start_run(new_run_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    return {"run_id": new_run_id, "source": source, "status": "active", "started_at": _serialize_dt(now)}


def _persist_reading(session, run_id, ts, values):
    row_data = {"run_id": run_id, "timestamp": ts}
    for col in SENSOR_COLS:
        val = values.get(col)
        row_data[col] = None if val is None else float(val)
    session.add(Reading(**row_data))
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
        return False
    return True


def _upsert_alert(session, run_id, pred, settings):
    alert_type = pred["risk_level"]
    if alert_type not in ("early_warning", "above_threshold"):
        return None

    stmt = (
        select(Alert)
        .where(
            Alert.run_id == run_id,
            Alert.sensor == pred["sensor"],
            Alert.alert_type == alert_type,
        )
        .order_by(desc(Alert.last_seen_at))
        .limit(1)
    )
    existing = session.execute(stmt).scalar_one_or_none()
    reasons_str = json.dumps(pred["top_reasons"])

    if existing is not None and not should_start_new_alert(
        existing.started_at,
        existing.last_seen_at,
        pred["timestamp"],
        settings["alert_merge_gap_s"],
        settings["alert_max_duration_s"],
    ):
        existing.last_seen_at = pred["timestamp"]
        existing.tick_count += 1
        if pred["probability"] is not None:
            if existing.peak_probability is None or pred["probability"] > existing.peak_probability:
                existing.peak_probability = pred["probability"]
        if pred["current_value"] is not None:
            if existing.peak_value is None or pred["current_value"] > existing.peak_value:
                existing.peak_value = pred["current_value"]
        existing.top_reasons_json = reasons_str
        return existing

    alert = Alert(
        run_id=run_id,
        sensor=pred["sensor"],
        alert_type=alert_type,
        started_at=pred["timestamp"],
        last_seen_at=pred["timestamp"],
        peak_probability=pred["probability"],
        peak_value=pred["current_value"],
        trigger_threshold=pred["threshold_used"],
        tick_count=1,
        top_reasons_json=reasons_str,
        model_key=pred["model_key"],
        status="active",
    )
    session.add(alert)
    return alert


def _format_result(result):
    preds_out = []
    for p in result["predictions"]:
        preds_out.append({
            "sensor": p["sensor"],
            "timestamp": _serialize_dt(p["timestamp"]),
            "risk_level": p["risk_level"],
            "probability": p["probability"],
            "threshold_used": p["threshold_used"],
            "current_value": p["current_value"],
            "top_reasons": p["top_reasons"],
            "latency_ms": round(p["latency_ms"], 3),
            "model_key": p["model_key"],
        })
    return {
        "status": result["status"],
        "accepted": result["accepted"],
        "run_id": result.get("run_id"),
        "gap_reset": result["gap_reset"],
        "history_seconds": result["history_seconds"],
        "required_history_seconds": result["required_history_seconds"],
        "timestamp": _serialize_dt(result["timestamp"]),
        "total_latency_ms": round(result.get("total_latency_ms", 0.0), 3),
        "predictions": preds_out,
    }


def _process_one(payload, state):
    service = state["service"]
    if payload.run_id is None and service.current_run_id is None:
        _start_new_run_in_db(state["session_factory"], service, run_id=None, source="direct")

    run_id = payload.run_id
    if run_id is not None and (run_id in service.ended_runs or run_id != service.current_run_id):
        raise HTTPException(
            status_code=409,
            detail=f"Reading rejected: run_id '{run_id}' is not the active run ('{service.current_run_id}')",
        )

    ts = parse_timestamp(payload.timestamp)
    result = service.ingest(ts, payload.values, run_id=service.current_run_id)
    if result["status"] == "stale_run":
        raise HTTPException(
            status_code=409,
            detail=f"Reading rejected: run_id '{payload.run_id}' is not active",
        )

    if result["accepted"]:
        active_run = result["run_id"]
        with state["session_factory"]() as session:
            _persist_reading(session, active_run, ts, payload.values)
            for pred in result["predictions"]:
                session.add(Prediction(
                    run_id=active_run,
                    timestamp=pred["timestamp"],
                    sensor=pred["sensor"],
                    probability=pred["probability"],
                    threshold_used=pred["threshold_used"],
                    risk_level=pred["risk_level"],
                    current_value=pred["current_value"],
                    top_reasons_json=json.dumps(pred["top_reasons"]),
                    latency_ms=pred["latency_ms"],
                    model_key=pred["model_key"],
                ))
                _upsert_alert(session, active_run, pred, state["settings"])
            session.commit()
    return _format_result(result)


@asynccontextmanager
async def lifespan(app):
    settings = get_settings()
    engine = make_engine(settings["mysql_dsn"])
    create_tables(engine)
    session_factory = make_session_factory(engine)
    bundle = load_model_bundle(
        settings["model_variant"],
        settings["threshold_budget"],
        settings["threshold_overrides"],
    )
    service = RollingPredictionService(
        model_bundle=bundle,
        warning_threshold=settings["warning_threshold"],
        top_shap_k=settings["top_shap_k"],
    )
    with session_factory() as session:
        old_runs = session.execute(select(Run)).scalars().all()
        for row in old_runs:
            if row.status == "active":
                row.status = "ended"
                row.ended_at = _utcnow()
            service.ended_runs.add(row.run_id)
        session.commit()

    app.state.ctx = {
        "settings": settings,
        "engine": engine,
        "session_factory": session_factory,
        "service": service,
    }
    yield
    engine.dispose()


app = FastAPI(title="Methane Early Warning API", lifespan=lifespan)


@app.get("/health")
def health():
    ctx = app.state.ctx
    db_ok = True
    db_error = None
    try:
        with ctx["engine"].connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        db_ok = False
        db_error = str(exc)

    return {
        "status": "ok" if db_ok else "degraded",
        "database_connected": db_ok,
        "database_error": db_error,
        "active_run_id": ctx["service"].current_run_id,
        "model_variant": ctx["settings"]["model_variant"],
        "threshold_budget": ctx["settings"]["threshold_budget"],
        "thresholds": {t: ctx["service"].model_bundle[t]["threshold"] for t in TARGETS},
        "history_seconds": max(len(ctx["service"].buffer) - 1, 0),
        "required_history_seconds": ctx["service"].max_lookback_s,
    }


@app.post("/runs/start")
def start_run(payload: RunStartPayload):
    ctx = app.state.ctx
    return _start_new_run_in_db(
        ctx["session_factory"],
        ctx["service"],
        run_id=payload.run_id,
        source=payload.source,
    )


@app.post("/readings")
def ingest_reading(payload: ReadingPayload):
    return _process_one(payload, app.state.ctx)


@app.post("/readings/batch")
def ingest_batch(payload: BatchReadingPayload):
    results = [_process_one(item, app.state.ctx) for item in payload.readings]
    return {"count": len(results), "results": results}


@app.get("/risk/latest")
def latest_risk():
    ctx = app.state.ctx
    out = {}
    for target in TARGETS:
        item = dict(ctx["service"].latest_risk[target])
        item["timestamp"] = _serialize_dt(item["timestamp"])
        out[target] = item
    return {"run_id": ctx["service"].current_run_id, "sensors": out}


@app.get("/alerts")
def recent_alerts(
    sensor: Optional[str] = Query(default=None),
    run_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
):
    ctx = app.state.ctx
    if sensor is not None and sensor not in TARGETS:
        raise HTTPException(status_code=400, detail=f"Unknown sensor: {sensor}")

    target_run = run_id if run_id is not None else ctx["service"].current_run_id
    if target_run is None:
        return {"run_id": None, "count": 0, "alerts": []}

    with ctx["session_factory"]() as session:
        stmt = select(Alert).where(Alert.run_id == target_run)
        if sensor is not None:
            stmt = stmt.where(Alert.sensor == sensor)
        stmt = stmt.order_by(desc(Alert.started_at), desc(Alert.id)).limit(limit)
        rows = session.execute(stmt).scalars().all()
        items = []
        for row in rows:
            items.append({
                "id": row.id,
                "run_id": row.run_id,
                "sensor": row.sensor,
                "alert_type": row.alert_type,
                "started_at": _serialize_dt(row.started_at),
                "last_seen_at": _serialize_dt(row.last_seen_at),
                "peak_probability": row.peak_probability,
                "peak_value": row.peak_value,
                "trigger_threshold": row.trigger_threshold,
                "tick_count": row.tick_count,
                "top_reasons": json.loads(row.top_reasons_json) if row.top_reasons_json else [],
                "model_key": row.model_key,
                "status": row.status,
            })
    return {"run_id": target_run, "count": len(items), "alerts": items}
