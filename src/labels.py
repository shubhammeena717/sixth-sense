import numpy as np

from src.features import (
    EVENT_MERGE_GAP_S,
    HORIZON_END_S,
    HORIZON_START_S,
    MM_SUSPECT_HIGH,
    MM_SUSPECT_LOW,
    WARNING_THRESHOLD,
    find_segment_bounds,
)


def _future_any_in_segments(flag, ts_sec, start_off, end_off):
    # Check each future window separately so it never crosses a time gap.
    n = len(flag)
    out = np.zeros(n, dtype=bool)
    valid = np.zeros(n, dtype=bool)
    for seg_start, seg_end in find_segment_bounds(ts_sec):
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


def find_merged_events(active_mask, ts_sec, merge_gap_s=EVENT_MERGE_GAP_S):
    idx = np.flatnonzero(active_mask)
    if len(idx) == 0:
        return []
    event_ts = ts_sec[idx]
    breaks = np.flatnonzero(np.diff(event_ts) > (1 + merge_gap_s)) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(idx)]))
    events = []
    for s, e in zip(starts, ends):
        i0 = int(idx[s])
        i1 = int(idx[e - 1])
        events.append((i0, i1))
    return events


def get_clean_active_mask(raw_values, ts_sec, threshold=WARNING_THRESHOLD, pulse_merge_gap_s=60):
    arr = np.asarray(raw_values, dtype=np.float32)
    raw_active = arr >= threshold
    suspect_high = arr > MM_SUSPECT_HIGH
    # Exclude pulses containing readings above the suspect limit.
    pulse_mask, pulse_count = _pulse_mask_containing_high(
        raw_active, suspect_high, ts_sec, merge_gap_s=pulse_merge_gap_s
    )
    clean_active = raw_active & (~pulse_mask)
    return clean_active, pulse_mask, pulse_count


def build_target_labels(
    raw_values,
    ts_sec,
    threshold=WARNING_THRESHOLD,
    start_off=HORIZON_START_S,
    end_off=HORIZON_END_S,
    exclude_bump_pulses=True,
):
    arr = np.asarray(raw_values, dtype=np.float32)
    suspect_high = arr > MM_SUSPECT_HIGH
    suspect_neg = arr < MM_SUSPECT_LOW
    if exclude_bump_pulses:
        active, pulse_mask, pulse_count = get_clean_active_mask(arr, ts_sec, threshold=threshold)
    else:
        active = arr >= threshold
        pulse_mask = np.zeros(len(arr), dtype=bool)
        pulse_count = 0

    y_future, valid_horizon = _future_any_in_segments(active.astype(np.int8), ts_sec, start_off, end_off)
    fut_high, _ = _future_any_in_segments(suspect_high.astype(np.int8), ts_sec, start_off, end_off)
    fut_neg, _ = _future_any_in_segments(suspect_neg.astype(np.int8), ts_sec, start_off, end_off)

    already_above = active & valid_horizon
    early_warning_pos = y_future & (~active) & valid_horizon

    return {
        "active": active.astype(np.int8),
        "bump_pulse": pulse_mask.astype(np.int8),
        "bump_pulse_count": int(pulse_count),
        "y_future": y_future.astype(np.int8),
        "already_above": already_above.astype(np.int8),
        "early_warning_pos": early_warning_pos.astype(np.int8),
        "valid_horizon": valid_horizon.astype(np.int8),
        "current_suspect_high": suspect_high.astype(np.int8),
        "current_suspect_neg": suspect_neg.astype(np.int8),
        "future_has_suspect_high": fut_high.astype(np.int8),
        "future_has_suspect_neg": fut_neg.astype(np.int8),
    }


def _pulse_mask_containing_high(active, suspect_high, ts_sec, merge_gap_s=60):
    events = find_merged_events(active, ts_sec, merge_gap_s=merge_gap_s)
    pulse_mask = np.zeros(len(active), dtype=bool)
    cluster_count = 0
    for i0, i1 in events:
        if np.any(suspect_high[i0:i1 + 1]):
            pulse_mask[i0:i1 + 1] = True
            cluster_count += 1
    return pulse_mask, cluster_count


def analyze_suspect_label_impact(raw_values, ts_sec, threshold=WARNING_THRESHOLD, merge_gap_s=EVENT_MERGE_GAP_S):
    arr = np.asarray(raw_values, dtype=np.float32)
    suspect_high = arr > MM_SUSPECT_HIGH
    suspect_neg = arr < MM_SUSPECT_LOW
    raw_active = arr >= threshold

    no_gt5_active = raw_active & (~suspect_high)
    pulse_mask, pulse_count = _pulse_mask_containing_high(raw_active, suspect_high, ts_sec, merge_gap_s=60)
    no_pulse_active = raw_active & (~pulse_mask)

    raw_y, valid = _future_any_in_segments(raw_active.astype(np.int8), ts_sec, HORIZON_START_S, HORIZON_END_S)
    no_gt5_y, _ = _future_any_in_segments(no_gt5_active.astype(np.int8), ts_sec, HORIZON_START_S, HORIZON_END_S)
    no_pulse_y, _ = _future_any_in_segments(no_pulse_active.astype(np.int8), ts_sec, HORIZON_START_S, HORIZON_END_S)
    fut_high, _ = _future_any_in_segments(suspect_high.astype(np.int8), ts_sec, HORIZON_START_S, HORIZON_END_S)
    fut_neg, _ = _future_any_in_segments(suspect_neg.astype(np.int8), ts_sec, HORIZON_START_S, HORIZON_END_S)

    events_raw = find_merged_events(raw_active, ts_sec, merge_gap_s=merge_gap_s)
    events_no_gt5 = find_merged_events(no_gt5_active, ts_sec, merge_gap_s=merge_gap_s)
    events_no_pulse = find_merged_events(no_pulse_active, ts_sec, merge_gap_s=merge_gap_s)

    events_with_high = sum(1 for i0, i1 in events_raw if np.any(suspect_high[i0:i1 + 1]))
    events_only_pulse = 0
    for i0, i1 in events_raw:
        if np.any(suspect_high[i0:i1 + 1]) and not np.any(no_pulse_active[i0:i1 + 1]):
            events_only_pulse += 1

    valid_n = int(np.sum(valid))
    raw_pos = int(np.sum(raw_y & valid))
    no_gt5_pos = int(np.sum(no_gt5_y & valid))
    no_pulse_pos = int(np.sum(no_pulse_y & valid))

    raw_early = int(np.sum(raw_y & (~raw_active) & valid))
    no_pulse_early = int(np.sum(no_pulse_y & (~no_pulse_active) & valid))

    return {
        "suspect_high_rows": int(np.sum(suspect_high)),
        "suspect_neg_rows": int(np.sum(suspect_neg)),
        "suspect_high_clusters_60s": pulse_count,
        "suspect_high_pulse_active_rows": int(np.sum(pulse_mask)),
        "valid_horizon_rows": valid_n,
        "raw_positive_rows": raw_pos,
        "raw_positive_rate": float(raw_pos / valid_n),
        "raw_early_warning_rows": raw_early,
        "raw_events_5m": len(events_raw),
        "events_5m_containing_gt5": events_with_high,
        "events_5m_pure_suspect_pulse": events_only_pulse,
        "exclude_gt5_only_positive_rows": no_gt5_pos,
        "exclude_gt5_only_diff_rows": int(raw_pos - no_gt5_pos),
        "exclude_gt5_only_events_5m": len(events_no_gt5),
        "exclude_gt5_pulse_positive_rows": no_pulse_pos,
        "exclude_gt5_pulse_diff_rows": int(raw_pos - no_pulse_pos),
        "exclude_gt5_pulse_diff_pct": float((raw_pos - no_pulse_pos) / raw_pos * 100.0) if raw_pos else 0.0,
        "exclude_gt5_pulse_early_warning_rows": no_pulse_early,
        "exclude_gt5_pulse_early_diff_rows": int(raw_early - no_pulse_early),
        "exclude_gt5_pulse_events_5m": len(events_no_pulse),
        "future_window_contains_gt5_rows": int(np.sum(fut_high & valid)),
        "future_window_contains_neg_rows": int(np.sum(fut_neg & valid)),
        "positive_rows_with_current_neg": int(np.sum(raw_y & suspect_neg & valid)),
    }
