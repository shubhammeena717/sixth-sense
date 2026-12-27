from collections import deque
from datetime import datetime
import json
import os
import time
import joblib
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src.features import (
    MAX_LOOKBACK_S,
    SENSOR_COLS,
    TARGETS,
    compute_features,
)

MODELS_METADATA_PATH = os.path.join("models", "metadata.json")


def parse_timestamp(value):
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    return datetime.fromisoformat(str(value).replace("Z", ""))


def should_start_new_alert(started_at, last_seen_at, current_ts, merge_gap_s, max_duration_s):
    gap_s = (current_ts - last_seen_at).total_seconds()
    dur_s = (current_ts - started_at).total_seconds()
    return (gap_s > (1 + merge_gap_s)) or (dur_s >= max_duration_s)


def classify_risk(current_value, probability, threshold_used, warning_threshold):
    if current_value is not None and current_value >= warning_threshold:
        return "above_threshold"
    if probability >= threshold_used:
        return "early_warning"
    return "normal"


def load_model_bundle(model_variant, threshold_budget, threshold_overrides=None, metadata_path=MODELS_METADATA_PATH):
    with open(metadata_path, "r", encoding="utf-8") as f:
        registry = json.load(f)

    overrides = threshold_overrides or {}
    bundle = {}
    for target in TARGETS:
        if model_variant not in registry["targets"][target]:
            raise ValueError(f"Unknown model_variant '{model_variant}' for {target}")
        entry = registry["targets"][target][model_variant]
        if threshold_budget not in entry["thresholds"]:
            raise ValueError(f"Unknown threshold_budget '{threshold_budget}' for {target}/{model_variant}")
        thr = float(overrides.get(target, entry["thresholds"][threshold_budget]))

        if entry["model_type"] == "logreg":
            model = joblib.load(entry["model_path"])
            explainer = None
        else:
            model = XGBClassifier()
            model.load_model(entry["model_path"])
            explainer = shap.TreeExplainer(model)

        bundle[target] = {
            "model": model,
            "explainer": explainer,
            "model_type": entry["model_type"],
            "model_key": f"{model_variant}@{threshold_budget}",
            "feature_columns": entry["feature_columns"],
            "threshold": thr,
        }
    return bundle


def top_shap_reasons(explainer, x_row, feature_columns, top_k=5):
    if explainer is None or top_k <= 0:
        return []
    sv = explainer.shap_values(x_row)
    row_sv = np.asarray(sv[0], dtype=np.float64)
    order = np.argsort(-np.abs(row_sv))[:top_k]
    reasons = []
    for idx in order:
        col = feature_columns[int(idx)]
        raw_val = x_row.iloc[0, int(idx)]
        reasons.append({
            "feature": col,
            "value": None if pd.isna(raw_val) else float(raw_val),
            "shap_value": float(row_sv[int(idx)]),
        })
    return reasons


class RollingPredictionService:
    def __init__(
        self,
        model_bundle,
        warning_threshold=1.0,
        max_lookback_s=MAX_LOOKBACK_S,
        top_shap_k=5,
        always_compute_shap=False,
    ):
        self.model_bundle = model_bundle
        self.warning_threshold = float(warning_threshold)
        self.max_lookback_s = int(max_lookback_s)
        self.top_shap_k = int(top_shap_k)
        self.always_compute_shap = bool(always_compute_shap)
        self.buffer = deque(maxlen=self.max_lookback_s + 1)
        self.last_ts = None
        self.current_run_id = None
        self.ended_runs = set()
        self.latest_risk = self._empty_latest_risk()

    def _empty_latest_risk(self):
        return {
            t: {
                "sensor": t,
                "timestamp": None,
                "risk_level": "warming_up",
                "probability": None,
                "threshold_used": self.model_bundle[t]["threshold"],
                "current_value": None,
                "top_reasons": [],
                "model_key": self.model_bundle[t]["model_key"],
            }
            for t in TARGETS
        }

    def reset(self):
        self.buffer.clear()
        self.last_ts = None
        self.latest_risk = self._empty_latest_risk()

    def start_run(self, run_id):
        if not run_id:
            raise ValueError("run_id is required")
        if run_id == self.current_run_id:
            return self.current_run_id
        if run_id in self.ended_runs:
            raise ValueError(f"run_id '{run_id}' has already ended")
        if self.current_run_id is not None:
            self.ended_runs.add(self.current_run_id)
        self.current_run_id = run_id
        self.reset()
        return self.current_run_id

    def _build_record(self, ts, sensors):
        rec = {"timestamp": ts}
        for col in SENSOR_COLS:
            val = sensors.get(col)
            rec[col] = np.nan if val is None else float(val)
        return rec

    def _warming_response(self, ts, gap_reset):
        preds = []
        for target in TARGETS:
            info = {
                "sensor": target,
                "timestamp": ts,
                "risk_level": "warming_up",
                "probability": None,
                "threshold_used": self.model_bundle[target]["threshold"],
                "current_value": None if np.isnan(self.buffer[-1][target]) else float(self.buffer[-1][target]),
                "top_reasons": [],
                "latency_ms": 0.0,
                "model_key": self.model_bundle[target]["model_key"],
            }
            self.latest_risk[target] = info
            preds.append(info)
        return {
            "status": "warming_up",
            "accepted": True,
            "run_id": self.current_run_id,
            "gap_reset": gap_reset,
            "history_seconds": max(len(self.buffer) - 1, 0),
            "required_history_seconds": self.max_lookback_s,
            "timestamp": ts,
            "predictions": preds,
        }

    def ingest(self, ts, sensors, run_id=None):
        ts = parse_timestamp(ts)
        if run_id is not None:
            if run_id in self.ended_runs or (self.current_run_id is not None and run_id != self.current_run_id):
                return {
                    "status": "stale_run",
                    "accepted": False,
                    "run_id": self.current_run_id,
                    "gap_reset": False,
                    "history_seconds": max(len(self.buffer) - 1, 0),
                    "required_history_seconds": self.max_lookback_s,
                    "timestamp": ts,
                    "predictions": [],
                }
            if self.current_run_id is None:
                self.start_run(run_id)

        gap_reset = False

        if self.last_ts is not None:
            delta_s = (ts - self.last_ts).total_seconds()
            if delta_s == 0:
                return {
                    "status": "duplicate",
                    "accepted": False,
                    "run_id": self.current_run_id,
                    "gap_reset": False,
                    "history_seconds": max(len(self.buffer) - 1, 0),
                    "required_history_seconds": self.max_lookback_s,
                    "timestamp": ts,
                    "predictions": [],
                }
            if delta_s < 0:
                return {
                    "status": "out_of_order",
                    "accepted": False,
                    "run_id": self.current_run_id,
                    "gap_reset": False,
                    "history_seconds": max(len(self.buffer) - 1, 0),
                    "required_history_seconds": self.max_lookback_s,
                    "timestamp": ts,
                    "predictions": [],
                }
            if delta_s > 1:
                self.buffer.clear()
                gap_reset = True

        self.buffer.append(self._build_record(ts, sensors))
        self.last_ts = ts

        if len(self.buffer) < self.max_lookback_s + 1:
            return self._warming_response(ts, gap_reset)

        t0 = time.perf_counter()
        buf_df = pd.DataFrame(list(self.buffer))
        mask = np.zeros(len(buf_df), dtype=bool)
        mask[-1] = True
        feat_row = compute_features(buf_df, sample_mask=mask)
        feat_ms = (time.perf_counter() - t0) * 1000.0

        preds = []
        for target in TARGETS:
            pt0 = time.perf_counter()
            entry = self.model_bundle[target]
            x_row = feat_row[entry["feature_columns"]]
            prob = float(entry["model"].predict_proba(x_row)[0, 1])
            raw_cur = self.buffer[-1][target]
            cur_val = None if np.isnan(raw_cur) else float(raw_cur)
            risk_level = classify_risk(cur_val, prob, entry["threshold"], self.warning_threshold)

            reasons = []
            if self.always_compute_shap or risk_level in ("early_warning", "above_threshold"):
                reasons = top_shap_reasons(
                    entry["explainer"], x_row, entry["feature_columns"], top_k=self.top_shap_k
                )
            lat_ms = feat_ms + (time.perf_counter() - pt0) * 1000.0

            info = {
                "sensor": target,
                "timestamp": ts,
                "risk_level": risk_level,
                "probability": prob,
                "threshold_used": entry["threshold"],
                "current_value": cur_val,
                "top_reasons": reasons,
                "latency_ms": lat_ms,
                "model_key": entry["model_key"],
            }
            self.latest_risk[target] = info
            preds.append(info)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "scored",
            "accepted": True,
            "run_id": self.current_run_id,
            "gap_reset": gap_reset,
            "history_seconds": len(self.buffer) - 1,
            "required_history_seconds": self.max_lookback_s,
            "timestamp": ts,
            "total_latency_ms": total_ms,
            "predictions": preds,
        }
