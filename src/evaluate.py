import numpy as np

from src.features import EVENT_MERGE_GAP_S, HORIZON_END_S, HORIZON_START_S
from src.labels import find_merged_events

MAX_EPISODE_DURATION_S = 600


def _split_episode_indices(alarm_ts, merge_gap_s, max_episode_duration_s):
    # Split long alarms so a continuous alarm cannot count as one alert.
    if len(alarm_ts) == 0:
        return []
    episodes = []
    start_i = 0
    for i in range(1, len(alarm_ts)):
        gap = int(alarm_ts[i] - alarm_ts[i - 1])
        dur = int(alarm_ts[i] - alarm_ts[start_i])
        if gap > (1 + merge_gap_s) or dur >= max_episode_duration_s:
            episodes.append((start_i, i))
            start_i = i
    episodes.append((start_i, len(alarm_ts)))
    return episodes


def _compute_alarm_time_pct(episode_ranges, alarm_ts, span_start, span_end, tick_step_s):
    span_s = float(max(span_end - span_start, 1))
    intervals = []
    for s_i, e_i in episode_ranges:
        a = max(int(alarm_ts[s_i]), span_start)
        b = min(int(alarm_ts[e_i - 1]) + tick_step_s, span_end)
        if b > a:
            intervals.append((a, b))
    if not intervals:
        return 0.0
    intervals.sort()
    covered = 0
    cur_a, cur_b = intervals[0]
    for a, b in intervals[1:]:
        if a <= cur_b:
            if b > cur_b:
                cur_b = b
        else:
            covered += cur_b - cur_a
            cur_a, cur_b = a, b
    covered += cur_b - cur_a
    return float(min(covered / span_s * 100.0, 100.0))


def evaluate_event_alarms(
    alarm_ts_sec,
    true_active_1hz,
    ts_sec_1hz,
    merge_gap_s=EVENT_MERGE_GAP_S,
    horizon_start_s=HORIZON_START_S,
    horizon_end_s=HORIZON_END_S,
    max_episode_duration_s=MAX_EPISODE_DURATION_S,
    tick_step_s=10,
):
    span_start = int(ts_sec_1hz[0])
    span_end = int(ts_sec_1hz[-1]) + 1
    span_days = float((span_end - span_start) / 86400.0)
    true_events_idx = find_merged_events(true_active_1hz, ts_sec_1hz, merge_gap_s=merge_gap_s)
    true_events = [(int(ts_sec_1hz[i0]), int(ts_sec_1hz[i1])) for i0, i1 in true_events_idx]
    n_events = len(true_events)

    alarm_ts = np.sort(np.unique(np.asarray(alarm_ts_sec, dtype=np.int64)))
    if len(alarm_ts) == 0:
        return {
            "span_days": round(span_days, 4),
            "true_events": n_events,
            "alarm_episodes": 0,
            "early_alarm_episodes": 0,
            "already_above_alarm_episodes": 0,
            "alarm_time_pct": 0.0,
            "early_detected_events_3_to_6m": 0,
            "early_recall_3_to_6m": 0.0 if n_events else None,
            "early_detected_events_pre": 0,
            "early_recall_pre": 0.0 if n_events else None,
            "total_detected_events": 0,
            "total_recall": 0.0 if n_events else None,
            "matched_early_episodes": 0,
            "false_alarm_episodes": 0,
            "early_precision": None,
            "false_alarms_per_day": 0.0,
            "lead_time_s_median": None,
            "lead_time_s_mean": None,
            "lead_time_s_min": None,
            "lead_time_s_max": None,
        }

    in_active_lookup = np.zeros(len(ts_sec_1hz), dtype=bool)
    for i0, i1 in true_events_idx:
        in_active_lookup[i0:i1 + 1] = True

    pos_in_grid = np.searchsorted(ts_sec_1hz, alarm_ts)
    valid_grid = (pos_in_grid < len(ts_sec_1hz)) & (
        ts_sec_1hz[np.minimum(pos_in_grid, len(ts_sec_1hz) - 1)] == alarm_ts
    )
    is_already_tick = np.zeros(len(alarm_ts), dtype=bool)
    is_already_tick[valid_grid] = in_active_lookup[pos_in_grid[valid_grid]]

    episode_ranges = _split_episode_indices(alarm_ts, merge_gap_s, max_episode_duration_s)
    alarm_time_pct = _compute_alarm_time_pct(episode_ranges, alarm_ts, span_start, span_end, tick_step_s)

    early_episodes = []
    already_episodes = []
    for s_i, e_i in episode_ranges:
        if bool(is_already_tick[s_i]):
            already_episodes.append((s_i, e_i))
        else:
            early_episodes.append((s_i, e_i))

    early_ticks = alarm_ts[~is_already_tick]
    ev_early_3_6 = 0
    ev_early_pre = 0
    ev_total = 0
    lead_times = []

    for ev_s, ev_e in true_events:
        in_3_6 = early_ticks[(early_ticks >= ev_s - horizon_end_s) & (early_ticks <= ev_s - horizon_start_s)]
        if len(in_3_6) > 0:
            ev_early_3_6 += 1
        in_pre = early_ticks[(early_ticks >= ev_s - horizon_end_s) & (early_ticks < ev_s)]
        if len(in_pre) > 0:
            ev_early_pre += 1
            lead_times.append(int(ev_s - in_pre[0]))
        in_any = alarm_ts[(alarm_ts >= ev_s - horizon_end_s) & (alarm_ts <= ev_e)]
        if len(in_any) > 0:
            ev_total += 1

    matched_early = 0
    for s_i, e_i in early_episodes:
        ep_ticks = alarm_ts[s_i:e_i]
        ep_early = ep_ticks[~is_already_tick[s_i:e_i]]
        hit = False
        for ev_s, _ in true_events:
            if np.any((ep_early >= ev_s - horizon_end_s) & (ep_early < ev_s)):
                hit = True
                break
        if hit:
            matched_early += 1

    false_alarms = len(early_episodes) - matched_early
    early_precision = float(matched_early / len(early_episodes)) if early_episodes else None

    return {
        "span_days": round(span_days, 4),
        "true_events": n_events,
        "alarm_episodes": len(episode_ranges),
        "early_alarm_episodes": len(early_episodes),
        "already_above_alarm_episodes": len(already_episodes),
        "alarm_time_pct": round(alarm_time_pct, 4),
        "early_detected_events_3_to_6m": ev_early_3_6,
        "early_recall_3_to_6m": float(ev_early_3_6 / n_events) if n_events else None,
        "early_detected_events_pre": ev_early_pre,
        "early_recall_pre": float(ev_early_pre / n_events) if n_events else None,
        "total_detected_events": ev_total,
        "total_recall": float(ev_total / n_events) if n_events else None,
        "matched_early_episodes": matched_early,
        "false_alarm_episodes": false_alarms,
        "early_precision": early_precision,
        "false_alarms_per_day": float(false_alarms / span_days),
        "lead_time_s_median": float(np.median(lead_times)) if lead_times else None,
        "lead_time_s_mean": float(np.mean(lead_times)) if lead_times else None,
        "lead_time_s_min": int(np.min(lead_times)) if lead_times else None,
        "lead_time_s_max": int(np.max(lead_times)) if lead_times else None,
    }
