import json
import os
import numpy as np
import pandas as pd

from src.evaluate import evaluate_event_alarms
from src.features import EVENT_MERGE_GAP_S, TARGETS, TIME_COLS, WARNING_THRESHOLD, extract_timestamps_sec
from src.labels import find_merged_events, get_clean_active_mask

DATA_PATH = os.path.join("data", "methane_data.csv")
PHASE2_REPORT_PATH = os.path.join("reports", "phase2_report.json")
OUT_REPORT_PATH = os.path.join("reports", "phase3_baseline.json")


def main():
    with open(PHASE2_REPORT_PATH, "r", encoding="utf-8") as f:
        p2 = json.load(f)

    cols = TIME_COLS + TARGETS
    dtypes = {c: np.int16 for c in TIME_COLS}
    for c in TARGETS:
        dtypes[c] = np.float32
    df = pd.read_csv(DATA_PATH, usecols=cols, dtype=dtypes)
    ts_sec = extract_timestamps_sec(df)

    splits = {name: (info["start_idx"], info["end_idx"]) for name, info in p2["splits"].items()}

    removed_summary = {}
    results = {}

    for target in TARGETS:
        vals = df[target].to_numpy()
        clean_active, pulse_mask, pulse_count = get_clean_active_mask(
            vals, ts_sec, threshold=WARNING_THRESHOLD, pulse_merge_gap_s=60
        )
        raw_active = vals >= WARNING_THRESHOLD
        raw_events = find_merged_events(raw_active, ts_sec, merge_gap_s=EVENT_MERGE_GAP_S)
        clean_events = find_merged_events(clean_active, ts_sec, merge_gap_s=EVENT_MERGE_GAP_S)

        removed_per_split = {}
        for split_name, (s, e) in splits.items():
            raw_ev_s = find_merged_events(raw_active[s:e], ts_sec[s:e], merge_gap_s=EVENT_MERGE_GAP_S)
            clean_ev_s = find_merged_events(clean_active[s:e], ts_sec[s:e], merge_gap_s=EVENT_MERGE_GAP_S)
            removed_per_split[split_name] = {
                "raw_events_5m": len(raw_ev_s),
                "clean_events_5m": len(clean_ev_s),
                "removed_events_5m": len(raw_ev_s) - len(clean_ev_s),
                "removed_active_rows_1hz": int(np.sum(pulse_mask[s:e])),
            }

        removed_summary[target] = {
            "total_bump_pulses_60s": int(pulse_count),
            "total_raw_events_5m": len(raw_events),
            "total_clean_events_5m": len(clean_events),
            "total_removed_events_5m": len(raw_events) - len(clean_events),
            "total_removed_active_rows_1hz": int(np.sum(pulse_mask)),
            "by_split": removed_per_split,
        }

        target_results = {}
        for split_name, (s, e) in splits.items():
            split_ts = ts_sec[s:e]
            split_active = clean_active[s:e]
            alarm_ts_1hz = split_ts[split_active]
            target_results[split_name] = evaluate_event_alarms(
                alarm_ts_sec=alarm_ts_1hz,
                true_active_1hz=split_active,
                ts_sec_1hz=split_ts,
                tick_step_s=1,
            )

            sample_mask = np.zeros(e - s, dtype=bool)
            sample_mask[::10] = True
            alarm_ts_10s = split_ts[split_active & sample_mask]
            target_results[f"{split_name}_10s_alarm_check"] = evaluate_event_alarms(
                alarm_ts_sec=alarm_ts_10s,
                true_active_1hz=split_active,
                ts_sec_1hz=split_ts,
                tick_step_s=10,
            )

        results[target] = target_results

    report = {
        "threshold": WARNING_THRESHOLD,
        "operator": ">=",
        "event_merge_gap_s": EVENT_MERGE_GAP_S,
        "bump_tests_excluded": True,
        "removed_bump_tests": removed_summary,
        "baseline_results": results,
    }

    os.makedirs(os.path.dirname(OUT_REPORT_PATH), exist_ok=True)
    with open(OUT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    for target in TARGETS:
        rm = removed_summary[target]
        print(
            f"REMOVED {target}: pulses={rm['total_bump_pulses_60s']} "
            f"events_5m={rm['total_raw_events_5m']}->{rm['total_clean_events_5m']} "
            f"rows={rm['total_removed_active_rows_1hz']}"
        )
        for split_name in ("train", "val", "test"):
            m = results[target][split_name]
            m10 = results[target][f"{split_name}_10s_alarm_check"]
            print(
                f"  {split_name}: events={m['true_events']} early_rec={m['early_recall_pre']:.3f} "
                f"total_rec={m['total_recall']:.3f} already_ep={m['already_above_alarm_episodes']} "
                f"fa/day={m['false_alarms_per_day']:.3f} lead_med={m['lead_time_s_median']} "
                f"| 10s_total_rec={m10['total_recall']:.3f}"
            )
    print(f"REPORT_SAVED={OUT_REPORT_PATH}")


if __name__ == "__main__":
    main()
