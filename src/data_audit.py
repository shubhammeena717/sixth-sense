import json
import os
import numpy as np
import pandas as pd

DATA_PATH = os.path.join("data", "methane_data.csv")
REPORT_PATH = os.path.join("reports", "data_audit.json")

TIME_COLS = ["year", "month", "day", "hour", "minute", "second"]
TARGETS = ["MM263", "MM264", "MM256"]
WARNING_THRESHOLD = 1.0
ALARM_THRESHOLD = 1.5
HORIZON_START_S = 180
HORIZON_END_S = 360

SENSOR_RANGES = {
    "AN311": (-5.0, 5.0),
    "AN422": (-5.0, 5.0),
    "AN423": (-5.0, 5.0),
    "RH1722": (0.0, 100.0),
    "RH1712": (0.0, 100.0),
    "MM252": (0.0, 5.0),
    "MM261": (0.0, 5.0),
    "MM262": (0.0, 5.0),
    "MM263": (0.0, 5.0),
    "MM264": (0.0, 5.0),
    "MM256": (0.0, 5.0),
    "MM211": (0.0, 5.0),
    "CM861": (0.0, 100.0),
    "CR863": (0.0, 250.0),
    "P_864": (0.0, 110.0),
    "TC862": (10.0, 40.0),
    "WM868": (0.0, 50.0),
    "AMP1_IR": (0.0, None),
    "AMP2_IR": (0.0, None),
    "DMP3_IR": (0.0, None),
    "DMP4_IR": (0.0, None),
    "AMP5_IR": (0.0, None),
    "V": (0.0, 100.0),
}

MM_THRESHOLDS = {
    "MM252": (1.5, 2.0),
    "MM261": (1.0, 1.5),
    "MM262": (0.6, 1.0),
    "MM263": (1.0, 1.5),
    "MM264": (1.0, 1.5),
    "MM256": (1.0, 1.5),
    "MM211": (1.5, 2.0),
}

POWER_COLS = ["AMP1_IR", "AMP2_IR", "DMP3_IR", "DMP4_IR", "AMP5_IR", "V"]


def longest_constant_run(values):
    if len(values) == 0:
        return 0, 0, 0
    changes = np.flatnonzero(values[1:] != values[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(values)]))
    lengths = ends - starts
    idx = int(np.argmax(lengths))
    return int(lengths[idx]), int(starts[idx]), int(ends[idx] - 1)


def count_long_runs(values, min_len):
    if len(values) == 0:
        return 0
    changes = np.flatnonzero(values[1:] != values[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(values)]))
    lengths = ends - starts
    return int(np.sum(lengths >= min_len))


def find_events(active_mask, ts_sec, merge_gap_s=0):
    idx = np.flatnonzero(active_mask)
    if len(idx) == 0:
        return []
    event_ts = ts_sec[idx]
    breaks = np.flatnonzero(np.diff(event_ts) > (1 + merge_gap_s)) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(idx)]))
    events = []
    for s, e in zip(starts, ends):
        start_i = int(idx[s])
        end_i = int(idx[e - 1])
        events.append((start_i, end_i, int(ts_sec[end_i] - ts_sec[start_i] + 1)))
    return events


def sliding_max_future_segmented(flag, gap_indices, start_off, end_off):
    n = len(flag)
    out = np.zeros(n, dtype=bool)
    valid = np.zeros(n, dtype=bool)
    cuts = [0] + [int(g) + 1 for g in gap_indices] + [n]
    for seg_start, seg_end in zip(cuts[:-1], cuts[1:]):
        seg = flag[seg_start:seg_end]
        m = len(seg)
        if m <= end_off:
            continue
        cs = np.empty(m + 1, dtype=np.int32)
        cs[0] = 0
        np.cumsum(seg, out=cs[1:])
        lo = np.arange(m - end_off) + start_off
        hi = np.arange(m - end_off) + end_off + 1
        out[seg_start:seg_end - end_off] = (cs[hi] - cs[lo]) > 0
        valid[seg_start:seg_end - end_off] = True
    return out, valid


def audit_target(values, ts_sec, gap_indices, total_days, threshold, strict, exclude_gt_5=False):
    if strict:
        active = values > threshold
    else:
        active = values >= threshold
    if exclude_gt_5:
        active = active & (values <= 5.0)

    n = len(values)
    pointwise_count = int(np.sum(active))
    pointwise_rate = float(pointwise_count / n)

    future_any, valid_horizon = sliding_max_future_segmented(
        active.astype(np.int8), gap_indices, HORIZON_START_S, HORIZON_END_S
    )
    if exclude_gt_5:
        valid_horizon = valid_horizon & (values <= 5.0)
    valid_n = int(np.sum(valid_horizon))
    pos_all = int(np.sum(future_any & valid_horizon))
    early_pos = int(np.sum(future_any & (~active) & valid_horizon))
    already_above = int(np.sum(active & valid_horizon))
    early_eligible = int(np.sum((~active) & valid_horizon))

    events_raw = find_events(active, ts_sec, merge_gap_s=0)
    events_5m = find_events(active, ts_sec, merge_gap_s=300)
    events_15m = find_events(active, ts_sec, merge_gap_s=900)
    events_30m = find_events(active, ts_sec, merge_gap_s=1800)

    dur_raw = np.array([e[2] for e in events_raw], dtype=np.int64) if events_raw else np.array([], dtype=np.int64)
    return {
        "threshold": threshold,
        "operator": ">" if strict else ">=",
        "exclude_gt_5": exclude_gt_5,
        "pointwise_count": pointwise_count,
        "pointwise_rate": pointwise_rate,
        "valid_horizon_rows": valid_n,
        "future_3_to_6m_positive_count": pos_all,
        "future_3_to_6m_positive_rate": float(pos_all / valid_n) if valid_n else None,
        "early_warning_positive_count": early_pos,
        "early_warning_rate_of_all_valid": float(early_pos / valid_n) if valid_n else None,
        "early_warning_rate_of_below_threshold": float(early_pos / early_eligible) if early_eligible else None,
        "already_above_count": already_above,
        "already_above_rate": float(already_above / valid_n) if valid_n else None,
        "events_raw": len(events_raw),
        "events_raw_per_day": float(len(events_raw) / total_days),
        "events_raw_duration_s_median": float(np.median(dur_raw)) if len(dur_raw) else None,
        "events_raw_duration_s_max": int(np.max(dur_raw)) if len(dur_raw) else None,
        "events_merge_5m": len(events_5m),
        "events_merge_5m_per_day": float(len(events_5m) / total_days),
        "events_merge_15m": len(events_15m),
        "events_merge_15m_per_day": float(len(events_15m) / total_days),
        "events_merge_30m": len(events_30m),
        "events_merge_30m_per_day": float(len(events_30m) / total_days),
    }


def value_counts_dict(arr):
    vals, cnts = np.unique(arr, return_counts=True)
    pairs = sorted(zip(vals.tolist(), cnts.tolist()), key=lambda x: -x[1])
    return {str(round(float(v), 4)): int(c) for v, c in pairs[:15]}


def main():
    header = list(pd.read_csv(DATA_PATH, nrows=0).columns)
    sensor_cols = [c for c in header if c not in TIME_COLS]
    dtypes = {c: np.int16 for c in TIME_COLS}
    for c in sensor_cols:
        dtypes[c] = np.float32

    df = pd.read_csv(DATA_PATH, dtype=dtypes)
    n_rows = len(df)
    file_bytes = os.path.getsize(DATA_PATH)

    ts = pd.to_datetime(df[TIME_COLS])
    ts_sec = ts.to_numpy(dtype="datetime64[s]").astype(np.int64)
    start_ts = ts.iloc[0]
    end_ts = ts.iloc[-1]
    span_s = int(ts_sec[-1] - ts_sec[0])
    total_days = span_s / 86400.0

    dt = np.diff(ts_sec)
    unique_dt, counts_dt = np.unique(dt, return_counts=True)
    dt_dist = {str(int(k)): int(v) for k, v in zip(unique_dt, counts_dt)}
    non_monotonic = int(np.sum(dt < 0))
    duplicate_ts = int(np.sum(dt == 0))
    gap_indices = np.flatnonzero(dt > 1)
    gaps = []
    for gi in gap_indices:
        gaps.append({
            "start": str(ts.iloc[gi]),
            "end": str(ts.iloc[gi + 1]),
            "gap_seconds": int(dt[gi] - 1),
        })
    gaps_sorted = sorted(gaps, key=lambda x: x["gap_seconds"], reverse=True)
    is_contiguous = (non_monotonic == 0) and (duplicate_ts == 0) and (len(gap_indices) == 0)

    missing_counts = {c: int(df[c].isna().sum()) for c in header}

    sensor_stats = {}
    range_violations = {}
    flatlines = {}

    for c in sensor_cols:
        arr = df[c].to_numpy()
        valid_arr = arr[~np.isnan(arr)]
        pcts = np.percentile(valid_arr, [0, 1, 50, 99, 100])
        sensor_stats[c] = {
            "min": float(pcts[0]),
            "p01": float(pcts[1]),
            "median": float(pcts[2]),
            "mean": float(np.mean(valid_arr)),
            "p99": float(pcts[3]),
            "max": float(pcts[4]),
            "std": float(np.std(valid_arr)),
            "zero_fraction": float(np.mean(valid_arr == 0)),
        }

        if c in SENSOR_RANGES:
            lo, hi = SENSOR_RANGES[c]
            below = int(np.sum(valid_arr < lo)) if lo is not None else 0
            above = int(np.sum(valid_arr > hi)) if hi is not None else 0
            range_violations[c] = {"below_min": below, "above_max": above, "doc_min": lo, "doc_max": hi}

        run_len, run_s, run_e = longest_constant_run(arr)
        flatlines[c] = {
            "longest_run_s": run_len,
            "longest_run_hours": round(run_len / 3600.0, 2),
            "longest_run_value": float(arr[run_s]),
            "longest_run_start": str(ts.iloc[run_s]),
            "longest_run_end": str(ts.iloc[run_e]),
            "runs_ge_1h": count_long_runs(arr, 3600),
            "runs_ge_6h": count_long_runs(arr, 21600),
        }

    f_side_vals = np.unique(df["F_SIDE"].to_numpy())
    f_side_counts = {str(float(v)): int(np.sum(df["F_SIDE"].to_numpy() == v)) for v in f_side_vals}
    f_side_unexpected = int(np.sum(~np.isin(df["F_SIDE"].to_numpy(), [0.0, 0.5, 1.0])))

    v_arr = df["V"].to_numpy()
    v_checks = {
        "eq_0": int(np.sum(v_arr == 0.0)),
        "between_0_and_3": int(np.sum((v_arr > 0.0) & (v_arr < 3.0))),
        "between_3_and_100": int(np.sum((v_arr >= 3.0) & (v_arr <= 100.0))),
        "gt_100": int(np.sum(v_arr > 100.0)),
    }

    mm_summary = {}
    for c, (w_thr, a_thr) in MM_THRESHOLDS.items():
        arr = df[c].to_numpy()
        mm_summary[c] = {
            "doc_warning_W": w_thr,
            "doc_alarm_A": a_thr,
            "rows_gt_W": int(np.sum(arr > w_thr)),
            "rows_ge_W": int(np.sum(arr >= w_thr)),
            "rows_gt_A": int(np.sum(arr > a_thr)),
            "rows_ge_A": int(np.sum(arr >= a_thr)),
        }

    target_audit = {}
    for c in TARGETS:
        arr = df[c].to_numpy()
        target_audit[c] = {
            "gt_1_0": audit_target(arr, ts_sec, gap_indices, total_days, WARNING_THRESHOLD, strict=True),
            "ge_1_0": audit_target(arr, ts_sec, gap_indices, total_days, WARNING_THRESHOLD, strict=False),
            "gt_1_0_le5": audit_target(arr, ts_sec, gap_indices, total_days, WARNING_THRESHOLD, strict=True, exclude_gt_5=True),
            "ge_1_0_le5": audit_target(arr, ts_sec, gap_indices, total_days, WARNING_THRESHOLD, strict=False, exclude_gt_5=True),
            "ge_1_5": audit_target(arr, ts_sec, gap_indices, total_days, ALARM_THRESHOLD, strict=False),
            "ge_1_5_le5": audit_target(arr, ts_sec, gap_indices, total_days, ALARM_THRESHOLD, strict=False, exclude_gt_5=True),
        }

    mm_cols = list(MM_THRESHOLDS.keys())
    mm_gt5_any = np.zeros(n_rows, dtype=bool)
    fault_value_samples = {}
    for c in mm_cols:
        arr = df[c].to_numpy()
        gt5 = arr > 5.0
        lt0 = arr < 0.0
        mm_gt5_any |= gt5
        fault_value_samples[c] = {
            "gt_5_values": value_counts_dict(arr[gt5]) if np.any(gt5) else {},
            "lt_0_values": value_counts_dict(arr[lt0]) if np.any(lt0) else {},
        }
    mm_gt5_counts = sum((df[c].to_numpy() > 5.0).astype(np.int8) for c in mm_cols)
    fault_value_samples["AN311_lt_neg5"] = value_counts_dict(df["AN311"].to_numpy()[df["AN311"].to_numpy() < -5.0])
    fault_value_samples["AN423_gt_5"] = value_counts_dict(df["AN423"].to_numpy()[df["AN423"].to_numpy() > 5.0])
    fault_value_samples["AMP1_IR_lt_0"] = value_counts_dict(df["AMP1_IR"].to_numpy()[df["AMP1_IR"].to_numpy() < 0.0])
    fault_value_samples["TC862_gt_40"] = value_counts_dict(df["TC862"].to_numpy()[df["TC862"].to_numpy() > 40.0])
    fault_value_samples["P_864_gt_110"] = value_counts_dict(df["P_864"].to_numpy()[df["P_864"].to_numpy() > 110.0])
    fault_value_samples["CR863_gt_250"] = value_counts_dict(df["CR863"].to_numpy()[df["CR863"].to_numpy() > 250.0])
    simultaneous_mm_gt5 = {
        str(int(k)): int(v)
        for k, v in zip(*np.unique(mm_gt5_counts[mm_gt5_any], return_counts=True))
    }

    drainage_cols = ["CM861", "CR863", "P_864", "TC862", "WM868"]
    drainage_first_nonzero = {}
    for c in drainage_cols:
        nz = np.flatnonzero(df[c].to_numpy() > 0)
        drainage_first_nonzero[c] = str(ts.iloc[nz[0]]) if len(nz) else None

    power_zero_all = np.ones(n_rows, dtype=bool)
    for c in POWER_COLS:
        power_zero_all &= (df[c].to_numpy() == 0)

    leakage_check = {}
    for c in TARGETS:
        arr = df[c].to_numpy()
        above_w = arr >= WARNING_THRESHOLD
        above_a = arr >= ALARM_THRESHOLD
        events_a = find_events(above_a, ts_sec, merge_gap_s=60)
        v_mean_normal = float(np.mean(v_arr[~above_w]))
        v_mean_at_w = float(np.mean(v_arr[above_w])) if np.any(above_w) else None
        v_mean_at_a = float(np.mean(v_arr[above_a])) if np.any(above_a) else None
        p_zero_normal = float(np.mean(power_zero_all[~above_w]))
        p_zero_at_w = float(np.mean(power_zero_all[above_w])) if np.any(above_w) else None
        p_zero_at_a = float(np.mean(power_zero_all[above_a])) if np.any(above_a) else None

        before_zero = []
        during_zero = []
        after_zero = []
        for s_i, e_i, _ in events_a:
            if s_i >= 300:
                before_zero.append(float(np.mean(power_zero_all[s_i - 300:s_i])))
            during_zero.append(float(np.mean(power_zero_all[s_i:e_i + 1])))
            if e_i + 301 <= n_rows:
                after_zero.append(float(np.mean(power_zero_all[e_i + 1:e_i + 301])))

        leakage_check[c] = {
            "V_mean_below_1_0": v_mean_normal,
            "V_mean_at_or_above_1_0": v_mean_at_w,
            "V_mean_at_or_above_1_5": v_mean_at_a,
            "all_power_zero_frac_below_1_0": p_zero_normal,
            "all_power_zero_frac_at_or_above_1_0": p_zero_at_w,
            "all_power_zero_frac_at_or_above_1_5": p_zero_at_a,
            "alarm_events_count": len(events_a),
            "alarm_all_power_zero_5m_before": float(np.mean(before_zero)) if before_zero else None,
            "alarm_all_power_zero_during": float(np.mean(during_zero)) if during_zero else None,
            "alarm_all_power_zero_5m_after": float(np.mean(after_zero)) if after_zero else None,
        }

    report = {
        "file_path": DATA_PATH,
        "file_bytes": file_bytes,
        "rows": n_rows,
        "column_count": len(header),
        "columns": header,
        "time_columns": TIME_COLS,
        "sensor_columns": sensor_cols,
        "start_time": str(start_ts),
        "end_time": str(end_ts),
        "span_seconds": span_s,
        "span_days": round(total_days, 4),
        "is_contiguous_1s": is_contiguous,
        "non_monotonic_steps": non_monotonic,
        "duplicate_timestamps": duplicate_ts,
        "dt_distribution": dt_dist,
        "gap_count": len(gaps),
        "total_missing_seconds": int(sum(g["gap_seconds"] for g in gaps)),
        "top_10_gaps": gaps_sorted[:10],
        "missing_values_per_col": missing_counts,
        "sensor_stats": sensor_stats,
        "range_violations": range_violations,
        "f_side_counts": f_side_counts,
        "f_side_unexpected_count": f_side_unexpected,
        "v_checks": v_checks,
        "flatlines": flatlines,
        "drainage_first_nonzero": drainage_first_nonzero,
        "mm_summary": mm_summary,
        "target_audit": target_audit,
        "fault_value_samples": fault_value_samples,
        "simultaneous_mm_gt5": simultaneous_mm_gt5,
        "leakage_check": leakage_check,
    }

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"ROWS={n_rows} COLS={len(header)} FILE_MB={file_bytes / (1024 * 1024):.1f}")
    print(f"RANGE={start_ts} -> {end_ts} ({total_days:.2f} days)")
    print(f"CONTIGUOUS_1S={is_contiguous} GAPS={len(gaps)} DUPLICATES={duplicate_ts} NON_MONOTONIC={non_monotonic}")
    print(f"DT_DIST={dt_dist}")
    print(f"MISSING_TOTAL={sum(missing_counts.values())}")
    for c in TARGETS:
        g = target_audit[c]["gt_1_0"]
        ge = target_audit[c]["ge_1_0"]
        print(
            f"{c} >1.0: pw={g['pointwise_rate']:.5f} fut3-6m={g['future_3_to_6m_positive_rate']:.5f} "
            f"early={g['early_warning_rate_of_all_valid']:.5f} already={g['already_above_rate']:.5f}"
        )
        print(
            f"{c} >=1.0: pw={ge['pointwise_rate']:.5f} fut3-6m={ge['future_3_to_6m_positive_rate']:.5f} "
            f"early={ge['early_warning_rate_of_all_valid']:.5f} already={ge['already_above_rate']:.5f}"
        )
    print(f"REPORT_SAVED={REPORT_PATH}")


if __name__ == "__main__":
    main()
