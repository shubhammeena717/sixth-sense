import numpy as np

from src.evaluate import evaluate_event_alarms


def test_always_on_alarm_splits_every_10_minutes():
    n = 86400
    ts = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    active = np.zeros(n, dtype=bool)
    active[43200:43230] = True

    alarm_ts = ts[::10]
    m = evaluate_event_alarms(alarm_ts, active, ts, tick_step_s=10)

    assert m["alarm_episodes"] == 144
    assert m["alarm_time_pct"] >= 99.0
    assert m["early_recall_pre"] == 1.0
    assert m["false_alarms_per_day"] >= 140.0
    assert m["early_precision"] < 0.05


def test_clean_single_early_warning():
    n = 86400
    ts = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    active = np.zeros(n, dtype=bool)
    active[10000:10030] = True

    alarm_ts = np.array([1_000_000 + 9760, 1_000_000 + 9770], dtype=np.int64)
    m = evaluate_event_alarms(alarm_ts, active, ts, tick_step_s=10)

    assert m["early_alarm_episodes"] == 1
    assert m["already_above_alarm_episodes"] == 0
    assert m["early_recall_pre"] == 1.0
    assert m["early_recall_3_to_6m"] == 1.0
    assert m["early_precision"] == 1.0
    assert m["false_alarms_per_day"] == 0.0
    assert m["lead_time_s_median"] == 240.0
    assert m["alarm_time_pct"] < 0.1


def test_reactive_alarm_counted_as_already_above():
    n = 86400
    ts = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    active = np.zeros(n, dtype=bool)
    active[10000:10030] = True

    alarm_ts = ts[active]
    m = evaluate_event_alarms(alarm_ts, active, ts, tick_step_s=1)

    assert m["early_alarm_episodes"] == 0
    assert m["already_above_alarm_episodes"] == 1
    assert m["early_recall_pre"] == 0.0
    assert m["total_recall"] == 1.0
    assert m["false_alarms_per_day"] == 0.0
    assert m["lead_time_s_median"] is None
