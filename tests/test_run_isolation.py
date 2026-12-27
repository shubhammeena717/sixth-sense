from datetime import datetime, timedelta
from fastapi import HTTPException
import numpy as np
import pytest
from sqlalchemy import func, select

from src.api import ReadingPayload, _process_one, _start_new_run_in_db
from src.dashboard_data import fetch_recent_readings
from src.db import Alert, Prediction, Reading, Run, create_tables, make_engine, make_session_factory
from src.features import SENSOR_COLS, TARGETS
from src.service import RollingPredictionService


class StepModel:
    def predict_proba(self, x):
        return np.array([[0.1, 0.9]], dtype=np.float32)


def _make_state():
    engine = make_engine("sqlite:///:memory:")
    create_tables(engine)
    session_factory = make_session_factory(engine)
    bundle = {
        t: {
            "model": StepModel(),
            "explainer": None,
            "model_type": "dummy",
            "model_key": "dummy",
            "feature_columns": [t],
            "threshold": 0.5,
        }
        for t in TARGETS
    }
    service = RollingPredictionService(bundle, warning_threshold=1.0, max_lookback_s=2)
    settings = {
        "alert_merge_gap_s": 300,
        "alert_max_duration_s": 600,
    }
    return engine, session_factory, service, {
        "settings": settings,
        "engine": engine,
        "session_factory": session_factory,
        "service": service,
    }


def _sensors(ch4):
    d = {c: 0.0 for c in SENSOR_COLS}
    for t in TARGETS:
        d[t] = ch4
    return d


def test_replay_same_window_twice_isolates_runs_and_rejects_old_run():
    engine, session_factory, service, state = _make_state()
    base = datetime(2014, 5, 29, 1, 50, 0)

    _start_new_run_in_db(session_factory, service, run_id="run_1", source="replay")
    for i in range(6):
        ch4 = 1.2 if i >= 4 else 0.3
        _process_one(
            ReadingPayload(run_id="run_1", timestamp=(base + timedelta(seconds=i)).isoformat(), values=_sensors(ch4)),
            state,
        )

    _start_new_run_in_db(session_factory, service, run_id="run_2", source="replay")
    assert service.current_run_id == "run_2"
    assert service.last_ts is None
    assert len(service.buffer) == 0

    with pytest.raises(HTTPException) as exc:
        _process_one(
            ReadingPayload(run_id="run_1", timestamp=(base + timedelta(seconds=6)).isoformat(), values=_sensors(0.4)),
            state,
        )
    assert exc.value.status_code == 409

    for i in range(2):
        ts = base + timedelta(seconds=i)
        res = _process_one(
            ReadingPayload(run_id="run_2", timestamp=ts.isoformat(), values=_sensors(0.3)),
            state,
        )
        assert res["status"] == "warming_up"
        assert res["run_id"] == "run_2"

    latest_r2 = base + timedelta(seconds=1)
    chart_r2 = fetch_recent_readings(engine, minutes=15, run_id="run_2")
    assert chart_r2["ok"] is True
    assert len(chart_r2["df"]) == 2
    assert chart_r2["df"]["timestamp"].max() <= latest_r2

    with session_factory() as session:
        r1_readings = session.execute(select(func.count()).select_from(Reading).where(Reading.run_id == "run_1")).scalar_one()
        r2_readings = session.execute(select(func.count()).select_from(Reading).where(Reading.run_id == "run_2")).scalar_one()
        r1_alerts = session.execute(select(Alert).where(Alert.run_id == "run_1")).scalars().all()
        r2_alerts = session.execute(select(Alert).where(Alert.run_id == "run_2")).scalars().all()
        runs = session.execute(select(Run)).scalars().all()
        r2_preds = session.execute(select(Prediction).where(Prediction.run_id == "run_2")).scalars().all()

    assert r1_readings == 6
    assert r2_readings == 2
    assert len(r1_alerts) > 0
    assert len(r2_alerts) == 0
    assert all(a.started_at <= latest_r2 and a.last_seen_at <= latest_r2 for a in r2_alerts)
    assert all(p.timestamp <= latest_r2 for p in r2_preds)
    assert {r.run_id: r.status for r in runs} == {"run_1": "ended", "run_2": "active"}

    engine.dispose()
