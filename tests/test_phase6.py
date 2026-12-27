from datetime import datetime, timedelta

from src.dashboard_data import (
    compute_staleness,
    format_shap_reason,
    format_status,
    load_model_limits,
)


def test_format_shap_reason_plain_and_non_causal():
    out = format_shap_reason({
        "feature": "MM264_roll_max_300s",
        "value": 0.9,
        "shap_value": 1.25,
    })
    text = out["plain_text"].lower()
    assert "mm264" in text
    assert "5 minutes" in text
    assert "model risk score up" in text
    assert "cause" not in text
    assert "trigger" not in text
    assert out["feature"] == "MM264_roll_max_300s"

    down = format_shap_reason({
        "feature": "BA1723_roc_900s",
        "value": -0.02,
        "shap_value": -0.15,
    })
    assert "pushed the model risk score down" in down["plain_text"].lower()
    assert "cause" not in down["plain_text"].lower()


def test_staleness_threshold_10s():
    now = datetime(2026, 12, 26, 12, 0, 20)
    stale_none, age_none = compute_staleness(None, now_utc=now, stale_after_s=10.0)
    assert stale_none is True
    assert age_none is None

    fresh, age_fresh = compute_staleness(now - timedelta(seconds=5), now_utc=now, stale_after_s=10.0)
    assert fresh is False
    assert age_fresh == 5.0

    stale, age_stale = compute_staleness(now - timedelta(seconds=11), now_utc=now, stale_after_s=10.0)
    assert stale is True
    assert age_stale == 11.0


def test_status_labels_not_color_only():
    for key in ("warming_up", "normal", "early_warning", "above_threshold", "stale"):
        label, icon, color = format_status(key)
        assert label
        assert icon.startswith(":material/")
        assert color


def test_load_model_limits_reads_reports():
    info = load_model_limits("xgboost_no_cutter", "2.0")
    assert info["test_seen_before_fix"] is True
    assert list(info["rows"]["Sensor"]) == ["MM263", "MM264", "MM256"]
    assert all(v == 0.0 for v in info["rows"]["Baseline early recall"])
