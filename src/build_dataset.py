import json
import os
import numpy as np
import pandas as pd

from src.features import (
    EVENT_MERGE_GAP_S,
    HORIZON_END_S,
    HORIZON_START_S,
    MAX_LOOKBACK_S,
    PURGE_GAP_S,
    SENSOR_COLS,
    TARGETS,
    TIME_COLS,
    WARNING_THRESHOLD,
    compute_features,
    extract_timestamps_sec,
    find_segment_bounds,
    get_feature_columns,
    get_power_reactive_features,
)
from src.labels import analyze_suspect_label_impact, build_target_labels, find_merged_events

DATA_PATH = os.path.join("data", "methane_data.csv")
OUT_DIR = os.path.join("data", "processed")
REPORT_PATH = os.path.join("reports", "phase2_report.json")
SAMPLE_STEP_S = 10


def compute_split_ranges(n_rows, train_frac=0.60, val_frac=0.20, purge_gap_s=PURGE_GAP_S):
    train_end = int(n_rows * train_frac)
    val_start = train_end + purge_gap_s
    val_end = val_start + int(n_rows * val_frac)
    test_start = val_end + purge_gap_s
    test_end = n_rows
    return {
        "train": (0, train_end),
        "val": (val_start, val_end),
        "test": (test_start, test_end),
    }


def summarize_split(ts_sec, labels_by_target, start_idx, end_idx, sample_mask, valid_hist_all):
    sl = slice(start_idx, end_idx)
    span_days = float((ts_sec[end_idx - 1] - ts_sec[start_idx]) / 86400.0)
    sampled_rows = int(np.sum(sample_mask[sl]))
    summary = {
        "start_idx": int(start_idx),
        "end_idx": int(end_idx),
        "rows_1hz": int(end_idx - start_idx),
        "sampled_rows": sampled_rows,
        "span_days": round(span_days, 4),
        "targets": {},
    }
    for target in TARGETS:
        lb = labels_by_target[target]
        valid_1hz = (lb["valid_horizon"][sl] == 1) & (valid_hist_all[sl] == 1)
        valid_n = int(np.sum(valid_1hz))
        y_fut = lb["y_future"][sl] == 1
        already = lb["already_above"][sl] == 1
        early = lb["early_warning_pos"][sl] == 1
        active = lb["active"][sl] == 1

        events = find_merged_events(active, ts_sec[sl], merge_gap_s=EVENT_MERGE_GAP_S)
        sampled_valid = sample_mask[sl] & valid_1hz

        summary["targets"][target] = {
            "valid_1hz_rows": valid_n,
            "future_3_to_6m_pos_1hz": int(np.sum(y_fut & valid_1hz)),
            "future_3_to_6m_pos_rate_1hz": float(np.sum(y_fut & valid_1hz) / valid_n),
            "early_warning_pos_1hz": int(np.sum(early & valid_1hz)),
            "early_warning_rate_1hz": float(np.sum(early & valid_1hz) / valid_n),
            "already_above_1hz": int(np.sum(already & valid_1hz)),
            "already_above_rate_1hz": float(np.sum(already & valid_1hz) / valid_n),
            "events_5m_merged": len(events),
            "events_5m_per_day": float(len(events) / span_days),
            "sampled_valid_rows": int(np.sum(sampled_valid)),
            "sampled_pos_rows": int(np.sum(y_fut & sampled_valid)),
            "sampled_early_warning_rows": int(np.sum(early & sampled_valid)),
            "sampled_already_above_rows": int(np.sum(already & sampled_valid)),
            "sampled_suspect_high_in_future": int(np.sum((lb["future_has_suspect_high"][sl] == 1) & sampled_valid)),
            "sampled_suspect_neg_in_future": int(np.sum((lb["future_has_suspect_neg"][sl] == 1) & sampled_valid)),
        }
    return summary


def verify_live_parity(df, feat_df, feat_cols, n_checks=6):
    rng = np.random.default_rng(42)
    candidates = feat_df.index.to_numpy()
    chosen = rng.choice(candidates, size=min(n_checks, len(candidates)), replace=False)
    max_abs_diff = 0.0
    mismatches = 0
    for idx in chosen:
        idx = int(idx)
        win_start = max(0, idx - MAX_LOOKBACK_S)
        live_window = df.iloc[win_start:idx + 1]
        live_row = compute_features(live_window, sample_mask=np.array([False] * (len(live_window) - 1) + [True]))
        batch_vals = feat_df.loc[idx, feat_cols].to_numpy(dtype=np.float64)
        live_vals = live_row.iloc[0][feat_cols].to_numpy(dtype=np.float64)
        both_nan = np.isnan(batch_vals) & np.isnan(live_vals)
        one_nan = np.isnan(batch_vals) ^ np.isnan(live_vals)
        if np.any(one_nan):
            mismatches += int(np.sum(one_nan))
        valid = ~both_nan & ~one_nan
        if np.any(valid):
            diff = float(np.max(np.abs(batch_vals[valid] - live_vals[valid])))
            if diff > max_abs_diff:
                max_abs_diff = diff
            if diff > 1e-4:
                mismatches += 1
    return {
        "checks": int(len(chosen)),
        "max_abs_diff": max_abs_diff,
        "mismatches": mismatches,
        "passed": mismatches == 0,
    }


def main():
    dtypes = {c: np.int16 for c in TIME_COLS}
    for c in SENSOR_COLS:
        dtypes[c] = np.float32

    df = pd.read_csv(DATA_PATH, dtype=dtypes)
    n_rows = len(df)
    ts = pd.to_datetime(df[TIME_COLS])
    ts_sec = extract_timestamps_sec(df)

    valid_hist_all = np.zeros(n_rows, dtype=np.int8)
    for seg_start, seg_end in find_segment_bounds(ts_sec):
        if seg_end - seg_start > MAX_LOOKBACK_S:
            valid_hist_all[seg_start + MAX_LOOKBACK_S:seg_end] = 1

    labels_by_target = {}
    suspect_impact = {}
    for target in TARGETS:
        vals = df[target].to_numpy()
        labels_by_target[target] = build_target_labels(vals, ts_sec)
        suspect_impact[target] = analyze_suspect_label_impact(vals, ts_sec)

    sample_mask = np.zeros(n_rows, dtype=bool)
    sample_mask[::SAMPLE_STEP_S] = True

    splits = compute_split_ranges(n_rows)
    split_mask_any = np.zeros(n_rows, dtype=bool)
    for start_idx, end_idx in splits.values():
        split_mask_any[start_idx:end_idx] = True

    feat_cols = get_feature_columns()
    extract_mask = sample_mask & split_mask_any & (valid_hist_all == 1)
    feat_df = compute_features(df, sample_mask=extract_mask)

    valid_horizon_any = np.ones(n_rows, dtype=bool)
    for target in TARGETS:
        valid_horizon_any &= (labels_by_target[target]["valid_horizon"] == 1)
    feat_df = feat_df.loc[valid_horizon_any[feat_df.index]].copy()

    parity = verify_live_parity(df, feat_df, feat_cols, n_checks=6)
    if not parity["passed"]:
        raise RuntimeError(f"Live feature parity failed: {parity}")

    os.makedirs(OUT_DIR, exist_ok=True)
    split_summaries = {}

    for split_name, (start_idx, end_idx) in splits.items():
        idx_mask = (feat_df.index >= start_idx) & (feat_df.index < end_idx)
        sub = feat_df.loc[idx_mask].copy()
        row_idx = sub.index.to_numpy()
        sub.insert(0, "row_idx", row_idx.astype(np.int32))
        sub.insert(1, "timestamp", ts.iloc[row_idx].to_numpy())
        for target in TARGETS:
            lb = labels_by_target[target]
            sub[f"y_{target}"] = lb["y_future"][row_idx]
            sub[f"already_above_{target}"] = lb["already_above"][row_idx]
            sub[f"early_pos_{target}"] = lb["early_warning_pos"][row_idx]
            sub[f"fut_suspect_high_{target}"] = lb["future_has_suspect_high"][row_idx]
            sub[f"fut_suspect_neg_{target}"] = lb["future_has_suspect_neg"][row_idx]

        out_path = os.path.join(OUT_DIR, f"{split_name}.parquet")
        sub.to_parquet(out_path, index=False)

        s_info = summarize_split(ts_sec, labels_by_target, start_idx, end_idx, sample_mask, valid_hist_all)
        s_info["start_time"] = str(ts.iloc[start_idx])
        s_info["end_time"] = str(ts.iloc[end_idx - 1])
        s_info["parquet_path"] = out_path
        s_info["parquet_rows"] = int(len(sub))
        s_info["parquet_mb"] = round(os.path.getsize(out_path) / (1024 * 1024), 2)
        split_summaries[split_name] = s_info

    report = {
        "threshold": WARNING_THRESHOLD,
        "operator": ">=",
        "horizon_start_s": HORIZON_START_S,
        "horizon_end_s": HORIZON_END_S,
        "event_merge_gap_s": EVENT_MERGE_GAP_S,
        "max_lookback_s": MAX_LOOKBACK_S,
        "purge_gap_s": PURGE_GAP_S,
        "sample_step_s": SAMPLE_STEP_S,
        "feature_count": len(feat_cols),
        "feature_columns": feat_cols,
        "power_reactive_features": get_power_reactive_features(),
        "parity_check": parity,
        "suspect_label_impact": suspect_impact,
        "splits": split_summaries,
    }

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"FEATURES={len(feat_cols)} SAMPLE_STEP_S={SAMPLE_STEP_S} PURGE_GAP_S={PURGE_GAP_S}")
    print(f"PARITY={parity}")
    for split_name, info in split_summaries.items():
        ev_str = " ".join(f"{t}={info['targets'][t]['events_5m_merged']}" for t in TARGETS)
        print(f"SPLIT {split_name}: {info['start_time']} -> {info['end_time']} rows={info['parquet_rows']} ({info['parquet_mb']} MB) events_5m=[{ev_str}]")
    print(f"REPORT_SAVED={REPORT_PATH}")


if __name__ == "__main__":
    main()
