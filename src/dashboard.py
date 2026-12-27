import os
from pathlib import Path
import sys

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd
import streamlit as st

from src.config import get_settings
from src.dashboard_data import (
    STALE_AFTER_S,
    compute_staleness,
    fetch_api_snapshot,
    fetch_recent_readings,
    format_shap_reason,
    format_status,
    get_db_engine,
    load_model_limits,
)
from src.features import TARGETS

st.set_page_config(
    page_title="Methane early warning monitor",
    page_icon=":material/monitoring:",
    layout="wide",
)

settings = get_settings()
default_api_url = os.getenv("API_URL", f"http://{settings['api_host']}:18000")


@st.cache_resource
def _cached_engine():
    return get_db_engine()


@st.cache_data(ttl=60)
def _cached_limits(model_variant, budget):
    return load_model_limits(model_variant, budget)


st.title("Methane early warning monitor", icon=":material/monitoring:", anchor=False)
st.caption(
    "Prototype monitoring dashboard for MM263, MM264, and MM256 (3 to 6 minute forecast). "
    "Not a certified mine safety system."
)

with st.container(horizontal=True, vertical_alignment="bottom"):
    api_url = st.text_input("FastAPI base URL", value=default_api_url, key="api_url")
    refresh_on = st.toggle("Auto-refresh (2s)", value=True, key="refresh_on")
    selected_sensor = st.segmented_control(
        "Chart sensor filter",
        ["All"] + TARGETS,
        default="All",
        required=True,
        key="chart_sensor",
    )


def _render_chart(df, alerts, sensor_filter):
    if df.empty:
        st.info("No readings in the last 15 minutes yet.", title="Waiting for data")
        return

    chart_df = df.copy()
    chart_df["ts"] = pd.to_datetime(chart_df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    sensors_to_show = TARGETS if sensor_filter == "All" else [sensor_filter]

    series = []
    for idx, sensor in enumerate(sensors_to_show):
        s_cfg = {
            "type": "line",
            "name": sensor,
            "showSymbol": False,
            "encode": {"x": "ts", "y": sensor},
        }
        if idx == 0:
            s_cfg["markLine"] = {
                "symbol": "none",
                "label": {
                    "position": "insideEndTop",
                    "formatter": "{b}",
                },
                "data": [
                    {"yAxis": 1.0, "name": "Warning 1.0%"},
                    {"yAxis": 1.5, "name": "Alarm 1.5%"},
                ],
            }
        series.append(s_cfg)

    ts_set = set(chart_df["ts"].tolist())
    marker_points = []
    for al in alerts:
        if al["sensor"] not in sensors_to_show:
            continue
        start_s = pd.to_datetime(al["started_at"]).strftime("%Y-%m-%d %H:%M:%S")
        if start_s in ts_set:
            val_rows = chart_df.loc[chart_df["ts"] == start_s, al["sensor"]]
            y_val = float(val_rows.iloc[0]) if not val_rows.empty and pd.notna(val_rows.iloc[0]) else 0.0
            marker_points.append({
                "name": f"{al['sensor']} {al['alert_type']}",
                "value": [start_s, y_val],
            })

    if marker_points:
        series.append({
            "type": "scatter",
            "name": "Alert start",
            "symbol": "diamond",
            "symbolSize": 12,
            "data": marker_points,
        })

    option = {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "confine": True},
        "dataset": {"source": chart_df[["ts"] + sensors_to_show]},
        "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
        "yAxis": {"type": "value", "name": "% CH4", "min": 0},
        "grid": {"left": 56, "right": 28, "top": 44, "bottom": 48, "containLabel": True},
        "series": series,
    }
    st.echarts_chart(
        option,
        height=340,
        width="stretch",
        key="methane_15m_chart",
        alt="Last 15 minutes of methane concentration for selected sensors with 1.0% warning and 1.5% alarm reference lines",
    )


def _render_live_content():
    api = fetch_api_snapshot(api_url)
    active_run_id = api["health"].get("active_run_id") if api["ok"] else None
    db = fetch_recent_readings(_cached_engine(), minutes=15, run_id=active_run_id)

    if api["ok"]:
        st.caption(f"Active run: {active_run_id or 'none (waiting for replay to start)'}")

    if not api["ok"]:
        st.error(
            f"Cannot reach FastAPI at {api_url}: {api['error']}",
            title="API unavailable",
        )
    if not db["ok"]:
        st.error(
            f"Cannot read from MySQL: {db['error']}",
            title="Database unavailable",
        )
    elif api["ok"] and not api["health"].get("database_connected", True):
        st.error(
            str(api["health"].get("database_error", "Health check reports database disconnected.")),
            title="API database link down",
        )

    is_stale, age_s = compute_staleness(db["latest_ingested_at"], stale_after_s=STALE_AFTER_S)
    if db["ok"] and active_run_id and is_stale:
        age_text = "no readings received yet" if age_s is None else f"last reading arrived {age_s:.0f}s ago"
        st.warning(
            f"Feed is stale ({age_text}). Cards keep the last known values.",
            title="Stale data feed",
        )
    elif api["ok"] and not active_run_id:
        st.info("No active replay run yet. Start a replay to populate this dashboard.", title="Waiting for run")

    cols = st.columns(3)
    for col, sensor in zip(cols, TARGETS):
        info = api["risk"].get(sensor, {}) if api["ok"] else {}
        raw_status = info.get("risk_level", "warming_up")
        display_status = "stale" if (is_stale and db["ok"] and active_run_id) else raw_status
        label, icon, badge_color = format_status(display_status)

        ch4 = info.get("current_value")
        prob = info.get("probability")
        thr = info.get("threshold_used")
        ts = info.get("timestamp")

        with col.card(sensor, icon=":material/sensors:", caption=f"Last reading: {ts or 'none'}"):
            st.badge(f"{label} ({display_status})", icon=icon, color=badge_color)
            m1, m2 = st.columns(2)
            m1.metric("Methane (% CH4)", "—" if ch4 is None else f"{ch4:.2f}%")
            m2.metric("Risk score", "—" if prob is None else f"{prob:.3f}")
            st.caption(
                f"Alert threshold: {'—' if thr is None else f'{thr:.3f}'} | "
                f"Model status: {raw_status}"
            )

    with st.card("Methane concentration (last 15 minutes)", icon=":material/show_chart:"):
        latest_ts = db["latest_timestamp"]
        run_alerts = [
            al for al in (api["alerts"] if api["ok"] else [])
            if (active_run_id is None or al.get("run_id") == active_run_id)
            and (latest_ts is None or pd.to_datetime(al["started_at"]) <= pd.to_datetime(latest_ts))
        ]
        _render_chart(db["df"], run_alerts, selected_sensor)

    with st.card("Recent alerts", icon=":material/notifications_active:"):
        alerts = api["alerts"] if api["ok"] else []
        if not alerts:
            st.info("No alerts recorded yet.", title="Alert log empty")
        else:
            table_rows = []
            for al in alerts:
                lbl, _, _ = format_status(al["alert_type"])
                table_rows.append({
                    "ID": al["id"],
                    "Sensor": al["sensor"],
                    "Status": lbl,
                    "Started": al["started_at"],
                    "Last seen": al["last_seen_at"],
                    "Ticks": al["tick_count"],
                    "Peak CH4 (%)": al["peak_value"],
                    "Peak risk": al["peak_probability"],
                    "Threshold": al["trigger_threshold"],
                })
            alert_df = pd.DataFrame(table_rows)
            event = st.dataframe(
                alert_df,
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="alerts_table",
                column_config={
                    "Peak CH4 (%)": st.column_config.NumberColumn(format="%.2f"),
                    "Peak risk": st.column_config.NumberColumn(format="%.3f"),
                    "Threshold": st.column_config.NumberColumn(format="%.3f"),
                },
                alt="Recent grouped alerts ordered newest first; select a row to inspect SHAP reasons",
            )
            sel = event.selection.rows if event and event.selection else []
            if sel and sel[0] < len(alerts):
                chosen = alerts[sel[0]]
                st.subheader(
                    f"Why the model flagged alert #{chosen['id']} ({chosen['sensor']})",
                    anchor=False,
                )
                st.caption(
                    "SHAP values show which inputs moved the model score for this alert. "
                    "They describe statistical model behavior, not physical causes."
                )
                reasons = chosen.get("top_reasons") or []
                if not reasons:
                    st.info("No SHAP details stored for this alert.")
                else:
                    formatted = [format_shap_reason(r) for r in reasons]
                    for item in formatted:
                        st.markdown(f"- {item['plain_text']}")
                    raw_df = pd.DataFrame([
                        {
                            "Raw feature": item["feature"],
                            "Value": item["value"],
                            "SHAP contribution": item["shap_value"],
                        }
                        for item in formatted
                    ])
                    st.dataframe(
                        raw_df,
                        hide_index=True,
                        column_config={
                            "Value": st.column_config.NumberColumn(format="%.4f"),
                            "SHAP contribution": st.column_config.NumberColumn(format="%.4f"),
                        },
                        alt="Raw feature names, values, and SHAP score contributions for the selected alert",
                    )


@st.fragment(run_every="2s")
def _auto_live_panel():
    _render_live_content()


if refresh_on:
    _auto_live_panel()
else:
    _render_live_content()

with st.card(
    "Model limits (prototype — not a safety system)",
    icon=":material/info:",
    caption=f"{settings['model_variant']} at @{settings['threshold_budget']} validation FA/day budget",
):
    limits = _cached_limits(settings["model_variant"], settings["threshold_budget"])
    st.dataframe(
        limits["rows"],
        hide_index=True,
        column_config={
            "Early recall (test)": st.column_config.NumberColumn(format="%.3f"),
            "Baseline early recall": st.column_config.NumberColumn(format="%.3f"),
            "False alarms / day": st.column_config.NumberColumn(format="%.2f"),
            "Alarm time (%)": st.column_config.NumberColumn(format="%.2f"),
            "Median lead (s)": st.column_config.NumberColumn(format="%.0f"),
        },
        alt="Frozen test-set early recall and false alarms per day compared with the reactive baseline",
    )
    if limits["test_seen_before_fix"]:
        st.caption(
            "Disclosure: the test set was already seen before the 10-minute alert-splitting evaluator fix. "
            "Test false alarms exceed the validation target because test activity is 3 to 4 times higher than validation. "
            "This dashboard is a portfolio prototype and must not replace certified mine gas monitoring."
        )
