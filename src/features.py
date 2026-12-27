import numpy as np
import pandas as pd

TIME_COLS = ["year", "month", "day", "hour", "minute", "second"]
TARGETS = ["MM263", "MM264", "MM256"]
ANEMOMETER_COLS = ["AN311", "AN422", "AN423"]
THP_COLS = ["TP1721", "RH1722", "BA1723", "TP1711", "RH1712", "BA1713"]
BARO_COLS = ["BA1723", "BA1713"]
MM_COLS = ["MM252", "MM261", "MM262", "MM263", "MM264", "MM256", "MM211"]
DRAINAGE_COLS = ["CM861", "CR863", "P_864", "TC862", "WM868"]
DRAINAGE_KEY_COLS = ["CM861", "WM868", "P_864"]
AMP_COLS = ["AMP1_IR", "AMP2_IR", "DMP3_IR", "DMP4_IR", "AMP5_IR"]
POWER_COLS = AMP_COLS + ["F_SIDE", "V"]
POWER_KEY_COLS = ["AMP1_IR", "AMP2_IR", "V"]
SENSOR_COLS = ANEMOMETER_COLS + THP_COLS + MM_COLS + DRAINAGE_COLS + POWER_COLS

WARNING_THRESHOLD = 1.0
HORIZON_START_S = 180
HORIZON_END_S = 360
EVENT_MERGE_GAP_S = 300

LAG_OFFSETS_S = (60, 180, 300, 600)
MM_ROLL_MEAN_S = (60, 300, 900)
MM_ROLL_STD_S = (300, 900)
MM_ROLL_MAX_S = (300, 900)
MM_RATE_OFFSETS_S = (60, 180, 300)
MAX_LOOKBACK_S = 900
PURGE_GAP_S = 1800

MM_SUSPECT_HIGH = 5.0
MM_SUSPECT_LOW = 0.0
AMP_SENTINEL = -255.0

INDICATOR_COLS = (
    ["amp_neg255_missing", "climate_dropout", "drainage_offline"]
    + [f"{c}_suspect_high" for c in MM_COLS]
    + [f"{c}_suspect_neg" for c in MM_COLS]
)


def extract_timestamps_sec(df):
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"])
    else:
        ts = pd.to_datetime(df[TIME_COLS])
    return ts.to_numpy(dtype="datetime64[s]").astype(np.int64)


def clean_frame(df):
    # Mark invalid readings as missing and keep flags for the model.
    cleaned = pd.DataFrame(index=df.index)
    for col in SENSOR_COLS:
        cleaned[col] = df[col].astype(np.float32)

    amp_bad = np.zeros(len(df), dtype=bool)
    for col in AMP_COLS:
        amp_bad |= (cleaned[col].to_numpy() == AMP_SENTINEL)
    for col in AMP_COLS:
        vals = cleaned[col].to_numpy().copy()
        vals[vals == AMP_SENTINEL] = np.nan
        cleaned[col] = vals

    climate_bad = np.ones(len(df), dtype=bool)
    for col in THP_COLS:
        climate_bad &= (cleaned[col].to_numpy() == 0.0)
    for col in THP_COLS:
        vals = cleaned[col].to_numpy().copy()
        vals[climate_bad] = np.nan
        cleaned[col] = vals

    drain_off = (
        (cleaned["CM861"].to_numpy() == 0.0)
        & (cleaned["P_864"].to_numpy() == 0.0)
        & (cleaned["TC862"].to_numpy() == 0.0)
    )
    for col in DRAINAGE_COLS:
        vals = cleaned[col].to_numpy().copy()
        vals[drain_off] = np.nan
        cleaned[col] = vals

    indicators = {
        "amp_neg255_missing": amp_bad.astype(np.int8),
        "climate_dropout": climate_bad.astype(np.int8),
        "drainage_offline": drain_off.astype(np.int8),
    }

    for col in MM_COLS:
        vals = cleaned[col].to_numpy().copy()
        high_flag = vals > MM_SUSPECT_HIGH
        neg_flag = vals < MM_SUSPECT_LOW
        indicators[f"{col}_suspect_high"] = high_flag.astype(np.int8)
        indicators[f"{col}_suspect_neg"] = neg_flag.astype(np.int8)
        vals[high_flag | neg_flag] = np.nan
        cleaned[col] = vals

    return cleaned, pd.DataFrame(indicators, index=df.index)


def find_segment_bounds(ts_sec):
    n = len(ts_sec)
    if n == 0:
        return []
    if n == 1:
        return [(0, 1)]
    dt = np.diff(ts_sec)
    breaks = np.flatnonzero(dt != 1) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _rate_per_minute(series, offset_s):
    return ((series - series.shift(offset_s)) / (offset_s / 60.0)).astype(np.float32)


def _compute_segment_features(seg_clean, seg_ind, pos_mask):
    out = {}
    for col in SENSOR_COLS:
        out[col] = seg_clean[col].to_numpy(dtype=np.float32)[pos_mask]
    for col in INDICATOR_COLS:
        out[col] = seg_ind[col].to_numpy(dtype=np.int8)[pos_mask]

    for col in MM_COLS:
        s = seg_clean[col]
        for lag_s in LAG_OFFSETS_S:
            out[f"{col}_lag_{lag_s}s"] = s.shift(lag_s).to_numpy(dtype=np.float32)[pos_mask]
        for win_s in MM_ROLL_MEAN_S:
            out[f"{col}_roll_mean_{win_s}s"] = (
                s.rolling(win_s, min_periods=1).mean().to_numpy(dtype=np.float32)[pos_mask]
            )
        for win_s in MM_ROLL_STD_S:
            out[f"{col}_roll_std_{win_s}s"] = (
                s.rolling(win_s, min_periods=2).std().to_numpy(dtype=np.float32)[pos_mask]
            )
        for win_s in MM_ROLL_MAX_S:
            out[f"{col}_roll_max_{win_s}s"] = (
                s.rolling(win_s, min_periods=1).max().to_numpy(dtype=np.float32)[pos_mask]
            )
        for off_s in MM_RATE_OFFSETS_S:
            out[f"{col}_roc_{off_s}s"] = _rate_per_minute(s, off_s).to_numpy(dtype=np.float32)[pos_mask]

    for col in ANEMOMETER_COLS:
        s = seg_clean[col]
        for win_s in (300, 900):
            out[f"{col}_roll_mean_{win_s}s"] = (
                s.rolling(win_s, min_periods=1).mean().to_numpy(dtype=np.float32)[pos_mask]
            )
        out[f"{col}_roc_300s"] = _rate_per_minute(s, 300).to_numpy(dtype=np.float32)[pos_mask]

    for col in BARO_COLS:
        s = seg_clean[col]
        out[f"{col}_roll_mean_900s"] = (
            s.rolling(900, min_periods=1).mean().to_numpy(dtype=np.float32)[pos_mask]
        )
        for off_s in (300, 900):
            out[f"{col}_roc_{off_s}s"] = _rate_per_minute(s, off_s).to_numpy(dtype=np.float32)[pos_mask]

    for col in DRAINAGE_KEY_COLS:
        s = seg_clean[col]
        for win_s in (300, 900):
            out[f"{col}_roll_mean_{win_s}s"] = (
                s.rolling(win_s, min_periods=1).mean().to_numpy(dtype=np.float32)[pos_mask]
            )
        out[f"{col}_roc_300s"] = _rate_per_minute(s, 300).to_numpy(dtype=np.float32)[pos_mask]

    for col in POWER_KEY_COLS:
        s = seg_clean[col]
        for win_s in (300, 900):
            out[f"{col}_roll_mean_{win_s}s"] = (
                s.rolling(win_s, min_periods=1).mean().to_numpy(dtype=np.float32)[pos_mask]
            )
        out[f"{col}_roc_60s"] = _rate_per_minute(s, 60).to_numpy(dtype=np.float32)[pos_mask]

    return pd.DataFrame(out)


def get_feature_columns():
    cols = list(SENSOR_COLS) + list(INDICATOR_COLS)
    for col in MM_COLS:
        cols.extend([f"{col}_lag_{lag_s}s" for lag_s in LAG_OFFSETS_S])
        cols.extend([f"{col}_roll_mean_{win_s}s" for win_s in MM_ROLL_MEAN_S])
        cols.extend([f"{col}_roll_std_{win_s}s" for win_s in MM_ROLL_STD_S])
        cols.extend([f"{col}_roll_max_{win_s}s" for win_s in MM_ROLL_MAX_S])
        cols.extend([f"{col}_roc_{off_s}s" for off_s in MM_RATE_OFFSETS_S])
    for col in ANEMOMETER_COLS:
        cols.extend([f"{col}_roll_mean_300s", f"{col}_roll_mean_900s", f"{col}_roc_300s"])
    for col in BARO_COLS:
        cols.extend([f"{col}_roll_mean_900s", f"{col}_roc_300s", f"{col}_roc_900s"])
    for col in DRAINAGE_KEY_COLS:
        cols.extend([f"{col}_roll_mean_300s", f"{col}_roll_mean_900s", f"{col}_roc_300s"])
    for col in POWER_KEY_COLS:
        cols.extend([f"{col}_roll_mean_300s", f"{col}_roll_mean_900s", f"{col}_roc_60s"])
    return cols


def get_power_reactive_features():
    cols = list(POWER_COLS)
    for col in POWER_KEY_COLS:
        cols.extend([f"{col}_roll_mean_300s", f"{col}_roll_mean_900s", f"{col}_roc_60s"])
    return cols


def compute_features(df, sample_mask=None):
    ts_sec = extract_timestamps_sec(df)
    cleaned, indicators = clean_frame(df)
    n = len(df)
    if sample_mask is None:
        keep_mask = np.ones(n, dtype=bool)
    else:
        keep_mask = np.asarray(sample_mask, dtype=bool)

    parts = []
    out_positions = []
    for seg_start, seg_end in find_segment_bounds(ts_sec):
        seg_keep = keep_mask[seg_start:seg_end]
        if not np.any(seg_keep):
            continue
        seg_clean = cleaned.iloc[seg_start:seg_end]
        seg_ind = indicators.iloc[seg_start:seg_end]
        feats = _compute_segment_features(seg_clean, seg_ind, seg_keep)
        seg_pos = np.flatnonzero(seg_keep)
        feats["valid_history"] = (seg_pos >= MAX_LOOKBACK_S).astype(np.int8)
        parts.append(feats)
        out_positions.append(seg_pos + seg_start)

    if not parts:
        empty = pd.DataFrame(columns=get_feature_columns() + ["valid_history"])
        return empty

    result = pd.concat(parts, ignore_index=True)
    result.index = np.concatenate(out_positions)
    return result
