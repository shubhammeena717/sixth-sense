from datetime import datetime, timedelta
import numpy as np

from src.features import MAX_LOOKBACK_S, SENSOR_COLS, TARGETS
from src.service import (
    RollingPredictionService,
    classify_risk,
    should_start_new_alert,
)


class DummyModel:
    def __init__(self, prob):
        self.prob = prob

    def predict_proba(self, x):
        return np.array([[1.0 - self.prob, self.prob]], dtype=np.float32)


def make_dummy_service(prob=0.2, threshold=0.6):
    bundle = {
        t: {
            "model": DummyModel(prob),
            "explainer": None,
            "model_type": "dummy",
            "model_key": "dummy",
            "feature_columns": [t],
            "threshold": threshold,
        }
        for t in TARGETS
    }
    return RollingPredictionService(bundle, warning_threshold=1.0, max_lookback_s=MAX_LOOKBACK_S)


def make_sensors(mm_val=0.3):
    data = {c: 0.0 for c in SENSOR_COLS}
    for t in TARGETS:
        data[t] = mm_val
    return data


def test_warmup_and_transition_to_scored():
    svc = make_dummy_service(prob=0.2, threshold=0.6)
    base = datetime(2014, 6, 1, 0, 0, 0)
    for i in range(MAX_LOOKBACK_S):
        res = svc.ingest(base + timedelta(seconds=i), make_sensors(0.3))
        assert res["status"] == "warming_up"
        assert all(p["risk_level"] == "warming_up" for p in res["predictions"])
        assert all(p["probability"] is None for p in res["predictions"])

    ready = svc.ingest(base + timedelta(seconds=MAX_LOOKBACK_S), make_sensors(0.3))
    assert ready["status"] == "scored"
    assert ready["history_seconds"] == MAX_LOOKBACK_S
    assert all(p["risk_level"] == "normal" for p in ready["predictions"])


def test_gap_resets_history_to_warmup():
    svc = make_dummy_service(prob=0.2, threshold=0.6)
    base = datetime(2014, 6, 1, 0, 0, 0)
    for i in range(MAX_LOOKBACK_S + 1):
        res = svc.ingest(base + timedelta(seconds=i), make_sensors(0.3))
    assert res["status"] == "scored"

    after_gap = svc.ingest(base + timedelta(seconds=MAX_LOOKBACK_S + 10), make_sensors(0.3))
    assert after_gap["status"] == "warming_up"
    assert after_gap["gap_reset"] is True
    assert after_gap["history_seconds"] == 0


def test_duplicate_and_out_of_order_rejected():
    svc = make_dummy_service(prob=0.2, threshold=0.6)
    base = datetime(2014, 6, 1, 0, 0, 0)
    svc.ingest(base, make_sensors(0.3))
    svc.ingest(base + timedelta(seconds=1), make_sensors(0.3))

    dup = svc.ingest(base + timedelta(seconds=1), make_sensors(0.4))
    assert dup["status"] == "duplicate"
    assert dup["accepted"] is False
    assert dup["history_seconds"] == 1

    ooo = svc.ingest(base, make_sensors(0.4))
    assert ooo["status"] == "out_of_order"
    assert ooo["accepted"] is False
    assert ooo["history_seconds"] == 1

    nxt = svc.ingest(base + timedelta(seconds=2), make_sensors(0.3))
    assert nxt["status"] == "warming_up"
    assert nxt["gap_reset"] is False
    assert nxt["history_seconds"] == 2


def test_above_threshold_not_labeled_early_warning():
    assert classify_risk(1.0, 0.99, 0.6, 1.0) == "above_threshold"
    assert classify_risk(1.2, 0.10, 0.6, 1.0) == "above_threshold"
    assert classify_risk(0.9, 0.80, 0.6, 1.0) == "early_warning"
    assert classify_risk(0.9, 0.40, 0.6, 1.0) == "normal"


def test_alert_grouping_matches_evaluator_rules():
    t0 = datetime(2014, 6, 1, 10, 0, 0)
    assert should_start_new_alert(t0, t0, t0 + timedelta(seconds=1), 300, 600) is False
    assert should_start_new_alert(t0, t0, t0 + timedelta(seconds=301), 300, 600) is False
    assert should_start_new_alert(t0, t0, t0 + timedelta(seconds=302), 300, 600) is True
    assert should_start_new_alert(t0, t0 + timedelta(seconds=590), t0 + timedelta(seconds=599), 300, 600) is False
    assert should_start_new_alert(t0, t0 + timedelta(seconds=590), t0 + timedelta(seconds=600), 300, 600) is True
