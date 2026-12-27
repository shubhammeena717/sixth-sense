from datetime import datetime, timedelta, timezone
import json
import os
import re
import httpx
import pandas as pd
from sqlalchemy import desc, func, select

from src.config import get_settings
from src.db import Reading, make_engine, make_session_factory
from src.features import TARGETS

PHASE3_REPORT = os.path.join("reports", "phase3_baseline.json")
PHASE4_FIXED_REPORT = os.path.join("reports", "phase4_models_fixed.json")
STALE_AFTER_S = 10.0

STATUS_META = {
    "warming_up": ("Warming up", ":material/hourglass_top:", "gray"),
    "normal": ("Normal", ":material/check_circle:", "green"),
    "early_warning": ("Early warning", ":material/warning:", "orange"),
    "above_threshold": ("Above threshold (>=1.0%)", ":material/error:", "red"),
    "stale": ("Stale (no data >10s)", ":material/sync_problem:", "violet"),
}

SENSOR_LABELS = {
    "AN311": "distant airflow speed at AN311",
    "AN422": "airflow speed at AN422",
    "AN423": "airflow speed at AN423",
    "TP1721": "temperature at TP1721",
    "RH1722": "humidity at RH1722",
    "BA1723": "barometric pressure at BA1723",
    "TP1711": "temperature at TP1711",
    "RH1712": "humidity at RH1712",
    "BA1713": "barometric pressure at BA1713",
    "MM252": "distant methane at MM252",
    "MM261": "methane at MM261",
    "MM262": "methane at MM262",
    "MM263": "methane at MM263",
    "MM264": "methane at MM264",
    "MM256": "methane at MM256",
    "MM211": "methane at MM211",
    "CM861": "drainage methane concentration at CM861",
    "CR863": "drainage pressure difference at CR863",
    "P_864": "drainage pipeline pressure at P_864",
    "TC862": "drainage pipeline temperature at TC862",
    "WM868": "drainage methane flow at WM868",
}


def format_status(status_key):
    return STATUS_META.get(status_key, ("Unknown", ":material/help:", "gray"))


def _duration_words(seconds):
    if seconds % 60 == 0:
        mins = seconds // 60
        return "1 minute" if mins == 1 else f"{mins} minutes"
    return f"{seconds} seconds"


def format_shap_reason(reason):
    raw_name = str(reason.get("feature", ""))
    shap_val = float(reason.get("shap_value", 0.0))
    val = reason.get("value")
    direction = "pushed the model risk score up" if shap_val >= 0 else "pushed the model risk score down"
    plain_subject = raw_name

    if raw_name in SENSOR_LABELS:
        plain_subject = f"Current {SENSOR_LABELS[raw_name]}"
    elif raw_name == "drainage_offline":
        plain_subject = "Drainage system offline flag"
    elif raw_name == "climate_dropout":
        plain_subject = "Climate sensor dropout flag"
    elif raw_name == "amp_neg255_missing":
        plain_subject = "Cutter current sensor fault flag"
    elif raw_name.endswith("_suspect_high"):
        base = raw_name.replace("_suspect_high", "")
        plain_subject = f"Suspect high reading flag (>5%) for {base}"
    elif raw_name.endswith("_suspect_neg"):
        base = raw_name.replace("_suspect_neg", "")
        plain_subject = f"Suspect negative reading flag for {base}"
    else:
        m = re.match(r"^([A-Za-z0-9_]+)_(roll_mean|roll_std|roll_max|lag|roc)_(\d+)s$", raw_name)
        if m:
            sensor, kind, sec_s = m.group(1), m.group(2), int(m.group(3))
            label = SENSOR_LABELS.get(sensor, sensor)
            win = _duration_words(sec_s)
            if kind == "roll_mean":
                plain_subject = f"Average {label} over the past {win}"
            elif kind == "roll_std":
                plain_subject = f"Volatility of {label} over the past {win}"
            elif kind == "roll_max":
                plain_subject = f"Peak {label} over the past {win}"
            elif kind == "lag":
                plain_subject = f"{label.capitalize()} from {win} earlier"
            elif kind == "roc":
                plain_subject = f"Rate of change in {label} over the past {win}"

    value_text = "missing" if val is None else f"{float(val):.3f}"
    plain = f"{plain_subject} (reading: {value_text}) {direction}."
    return {
        "plain_text": plain,
        "feature": raw_name,
        "value": None if val is None else float(val),
        "shap_value": shap_val,
    }


def compute_staleness(latest_ingested_at, now_utc=None, stale_after_s=STALE_AFTER_S):
    if latest_ingested_at is None:
        return True, None
    ref = now_utc or datetime.now(timezone.utc).replace(tzinfo=None)
    age_s = max((ref - latest_ingested_at).total_seconds(), 0.0)
    return age_s > stale_after_s, age_s


def fetch_api_snapshot(api_url, timeout_s=3.0):
    try:
        with httpx.Client(base_url=api_url, timeout=timeout_s, trust_env=False) as client:
            health_r = client.get("/health")
            health_r.raise_for_status()
            risk_r = client.get("/risk/latest")
            risk_r.raise_for_status()
            alerts_r = client.get("/alerts", params={"limit": 100})
            alerts_r.raise_for_status()
        return {
            "ok": True,
            "error": None,
            "health": health_r.json(),
            "risk": risk_r.json().get("sensors", {}),
            "alerts": alerts_r.json().get("alerts", []),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "health": {},
            "risk": {},
            "alerts": [],
        }


def get_db_engine():
    settings = get_settings()
    return make_engine(settings["mysql_dsn"])


def fetch_recent_readings(engine, minutes=15, run_id=None):
    if not run_id:
        return {
            "ok": True,
            "error": None,
            "df": pd.DataFrame(columns=["timestamp"] + TARGETS),
            "latest_timestamp": None,
            "latest_ingested_at": None,
        }
    try:
        session_factory = make_session_factory(engine)
        with session_factory() as session:
            latest_ts = session.execute(
                select(func.max(Reading.timestamp)).where(Reading.run_id == run_id)
            ).scalar_one_or_none()
            latest_ingested = session.execute(
                select(func.max(Reading.ingested_at)).where(Reading.run_id == run_id)
            ).scalar_one_or_none()
            if latest_ts is None:
                return {
                    "ok": True,
                    "error": None,
                    "df": pd.DataFrame(columns=["timestamp"] + TARGETS),
                    "latest_timestamp": None,
                    "latest_ingested_at": None,
                }
            cutoff = latest_ts - timedelta(minutes=minutes)
            stmt = (
                select(Reading.timestamp, Reading.MM263, Reading.MM264, Reading.MM256)
                .where(Reading.run_id == run_id, Reading.timestamp >= cutoff)
                .order_by(Reading.timestamp)
            )
            rows = session.execute(stmt).all()
        df = pd.DataFrame(rows, columns=["timestamp"] + TARGETS)
        return {
            "ok": True,
            "error": None,
            "df": df,
            "latest_timestamp": latest_ts,
            "latest_ingested_at": latest_ingested,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "df": pd.DataFrame(columns=["timestamp"] + TARGETS),
            "latest_timestamp": None,
            "latest_ingested_at": None,
        }


def load_model_limits(model_variant="xgboost_no_cutter", budget="2.0"):
    with open(PHASE4_FIXED_REPORT, "r", encoding="utf-8") as f:
        p4 = json.load(f)
    with open(PHASE3_REPORT, "r", encoding="utf-8") as f:
        p3 = json.load(f)

    rows = []
    for target in TARGETS:
        m = p4["results"][target][model_variant]["test_eval"][budget]
        b = p3["baseline_results"][target]["test"]
        rows.append({
            "Sensor": target,
            "Early recall (test)": m["early_recall_pre"],
            "False alarms / day": m["false_alarms_per_day"],
            "Alarm time (%)": m["alarm_time_pct"],
            "Baseline early recall": b["early_recall_pre"],
            "Median lead (s)": m["lead_time_s_median"],
        })
    return {
        "rows": pd.DataFrame(rows),
        "test_seen_before_fix": bool(p4.get("test_seen_before_fix", False)),
    }
