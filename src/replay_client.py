from datetime import datetime, timezone
import argparse
import json
import os
import time
import uuid
import httpx
import numpy as np
import pandas as pd

from sqlalchemy import func, select

from src.config import get_settings
from src.db import Alert, Prediction, Reading, make_engine, make_session_factory
from src.features import (
    MAX_LOOKBACK_S,
    SENSOR_COLS,
    TARGETS,
    TIME_COLS,
    WARNING_THRESHOLD,
    compute_features,
    extract_timestamps_sec,
)
from src.labels import find_merged_events, get_clean_active_mask
from src.service import load_model_bundle

DATA_PATH = os.path.join("data", "methane_data.csv")
PHASE2_REPORT_PATH = os.path.join("reports", "phase2_report.json")
OUT_REPORT_PATH = os.path.join("reports", "phase5_replay.json")


def select_test_window(target, warmup_s=MAX_LOOKBACK_S, pre_s=360, post_s=240):
    with open(PHASE2_REPORT_PATH, "r", encoding="utf-8") as f:
        p2 = json.load(f)
    test_start = int(p2["splits"]["test"]["start_idx"])
    test_end = int(p2["splits"]["test"]["end_idx"])

    dtypes = {c: np.int16 for c in TIME_COLS}
    for c in SENSOR_COLS:
        dtypes[c] = np.float32
    raw = pd.read_csv(DATA_PATH, dtype=dtypes)
    ts_sec = extract_timestamps_sec(raw)

    test_vals = raw[target].to_numpy()[test_start:test_end]
    test_ts = ts_sec[test_start:test_end]
    clean_active, _, _ = get_clean_active_mask(test_vals, test_ts, threshold=WARNING_THRESHOLD)
    events = find_merged_events(clean_active, test_ts, merge_gap_s=300)

    chosen = None
    for i0, i1 in events:
        if i0 >= warmup_s + pre_s and (i0 + post_s) < len(test_vals):
            chosen = (test_start + i0, test_start + i1)
            break
    if chosen is None:
        raise RuntimeError(f"No suitable real event found in test split for {target}")

    ev_start, ev_end = chosen
    win_start = ev_start - pre_s - warmup_s
    win_end = min(test_end, ev_start + post_s)
    slice_df = raw.iloc[win_start:win_end].copy().reset_index(drop=True)
    ts = pd.to_datetime(slice_df[TIME_COLS])
    slice_df.insert(0, "timestamp", ts)
    return slice_df, {
        "target": target,
        "event_start_time": str(pd.to_datetime(raw.iloc[[ev_start]][TIME_COLS]).iloc[0]),
        "event_end_time": str(pd.to_datetime(raw.iloc[[ev_end]][TIME_COLS]).iloc[0]),
        "window_start_idx": int(win_start),
        "window_end_idx": int(win_end),
        "total_rows": int(len(slice_df)),
        "warmup_rows": int(warmup_s),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--target", default="MM264", choices=TARGETS)
    parser.add_argument("--speed", type=float, default=0.0)
    parser.add_argument("--post-s", type=int, default=240)
    args = parser.parse_args()

    settings = get_settings()
    slice_df, meta = select_test_window(args.target, post_s=args.post_s)
    bundle = load_model_bundle(
        settings["model_variant"],
        settings["threshold_budget"],
        settings["threshold_overrides"],
    )

    batch_mask = np.zeros(len(slice_df), dtype=bool)
    batch_mask[MAX_LOOKBACK_S:] = True
    batch_feats = compute_features(slice_df, sample_mask=batch_mask)
    batch_probs = {}
    for target in TARGETS:
        entry = bundle[target]
        batch_probs[target] = entry["model"].predict_proba(batch_feats[entry["feature_columns"]])[:, 1]

    latencies_ms = []
    max_prob_diff = {t: 0.0 for t in TARGETS}
    risk_counts = {t: {} for t in TARGETS}
    warmup_count = 0
    scored_count = 0
    scored_idx = 0

    run_id = f"{args.target}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    with httpx.Client(base_url=args.url, timeout=30.0, trust_env=False) as client:
        start_resp = client.post("/runs/start", json={"run_id": run_id, "source": "replay"})
        start_resp.raise_for_status()
        for i in range(len(slice_df)):
            row = slice_df.iloc[i]
            values = {c: (None if pd.isna(row[c]) else float(row[c])) for c in SENSOR_COLS}
            payload = {"run_id": run_id, "timestamp": row["timestamp"].isoformat(), "values": values}
            t0 = time.perf_counter()
            resp = client.post("/readings", json=payload)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()
            body = resp.json()

            if body["status"] == "warming_up":
                warmup_count += 1
            elif body["status"] == "scored":
                scored_count += 1
                latencies_ms.append(wall_ms)
                for pred in body["predictions"]:
                    t = pred["sensor"]
                    lvl = pred["risk_level"]
                    risk_counts[t][lvl] = risk_counts[t].get(lvl, 0) + 1
                    diff = abs(float(pred["probability"]) - float(batch_probs[t][scored_idx]))
                    if diff > max_prob_diff[t]:
                        max_prob_diff[t] = diff
                scored_idx += 1

            if args.speed > 0:
                sleep_s = (1.0 / args.speed) - (wall_ms / 1000.0)
                if sleep_s > 0:
                    time.sleep(sleep_s)

        alerts_resp = client.get("/alerts", params={"run_id": run_id, "limit": 50})
        alerts_resp.raise_for_status()
        alerts_data = alerts_resp.json()

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    overall_max_diff = max(max_prob_diff.values()) if max_prob_diff else 0.0
    keeps_up = bool(np.percentile(lat_arr, 95) < 1000.0) if len(lat_arr) else False

    sample_idx = min(len(slice_df) - 1, MAX_LOOKBACK_S + 300)
    win_df = slice_df.iloc[sample_idx - MAX_LOOKBACK_S:sample_idx + 1].reset_index(drop=True)
    win_mask = np.zeros(len(win_df), dtype=bool)
    win_mask[-1] = True
    live_feat = compute_features(win_df, sample_mask=win_mask).iloc[0]
    batch_feat = batch_feats.iloc[sample_idx - MAX_LOOKBACK_S]
    feat_cols = bundle[TARGETS[0]]["feature_columns"]
    b_vals = batch_feat[feat_cols].to_numpy(dtype=np.float64)
    l_vals = live_feat[feat_cols].to_numpy(dtype=np.float64)
    valid_f = (~np.isnan(b_vals)) & (~np.isnan(l_vals))
    nan_mismatch = int(np.sum(np.isnan(b_vals) ^ np.isnan(l_vals)))
    max_feat_diff = float(np.max(np.abs(b_vals[valid_f] - l_vals[valid_f]))) if np.any(valid_f) else 0.0

    engine = make_engine(settings["mysql_dsn"])
    session_factory = make_session_factory(engine)
    with session_factory() as session:
        table_counts = {
            "readings": int(
                session.execute(select(func.count()).select_from(Reading).where(Reading.run_id == run_id)).scalar_one()
            ),
            "predictions": int(
                session.execute(select(func.count()).select_from(Prediction).where(Prediction.run_id == run_id)).scalar_one()
            ),
            "alerts": int(
                session.execute(select(func.count()).select_from(Alert).where(Alert.run_id == run_id)).scalar_one()
            ),
        }
        total_counts = {
            "readings": int(session.execute(select(func.count()).select_from(Reading)).scalar_one()),
            "predictions": int(session.execute(select(func.count()).select_from(Prediction)).scalar_one()),
            "alerts": int(session.execute(select(func.count()).select_from(Alert)).scalar_one()),
        }
    engine.dispose()

    report = {
        "run_id": run_id,
        "window": meta,
        "warmup_responses": warmup_count,
        "scored_responses": scored_count,
        "latency_ms_mean": round(float(np.mean(lat_arr)), 2),
        "latency_ms_p95": round(float(np.percentile(lat_arr, 95)), 2),
        "latency_ms_max": round(float(np.max(lat_arr)), 2),
        "keeps_up_with_1hz": keeps_up,
        "max_feature_diff": max_feat_diff,
        "feature_nan_mismatch": nan_mismatch,
        "max_prob_diff_by_sensor": max_prob_diff,
        "max_prob_diff_overall": overall_max_diff,
        "risk_level_counts": risk_counts,
        "alerts_returned": alerts_data["count"],
        "mysql_table_counts": table_counts,
        "mysql_total_counts_all_runs": total_counts,
    }
    os.makedirs(os.path.dirname(OUT_REPORT_PATH), exist_ok=True)
    with open(OUT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"RUN_ID={run_id}")
    print(f"WINDOW target={meta['target']} event={meta['event_start_time']} rows={meta['total_rows']}")
    print(f"WARMUP={warmup_count} SCORED={scored_count} ALERTS={alerts_data['count']}")
    print(f"LATENCY_MS mean={report['latency_ms_mean']} p95={report['latency_ms_p95']} max={report['latency_ms_max']} keeps_up_1hz={keeps_up}")
    print(f"MAX_FEAT_DIFF={max_feat_diff:.3e} NAN_MISMATCH={nan_mismatch}")
    print(f"MAX_PROB_DIFF={overall_max_diff:.3e} by_sensor={max_prob_diff}")
    print(f"MYSQL_COUNTS_RUN={table_counts} ALL_RUNS={total_counts}")
    print(f"RISK_COUNTS={risk_counts}")
    print(f"REPORT_SAVED={OUT_REPORT_PATH}")


if __name__ == "__main__":
    main()
