import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from src.evaluate import MAX_EPISODE_DURATION_S, evaluate_event_alarms
from src.features import TARGETS, TIME_COLS, WARNING_THRESHOLD, extract_timestamps_sec
from src.labels import build_target_labels

DATA_PATH = os.path.join("data", "methane_data.csv")
PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = "models"
PHASE2_REPORT_PATH = os.path.join("reports", "phase2_report.json")
OLD_PHASE4_PATH = os.path.join("reports", "phase4_models.json")
OUT_REPORT_PATH = os.path.join("reports", "phase4_models_fixed.json")
FA_BUDGETS = (0.5, 1.0, 2.0)
MAX_ALARM_TIME_PCT = 10.0


def load_clean_labels_1hz(splits):
    cols = TIME_COLS + TARGETS
    dtypes = {c: np.int16 for c in TIME_COLS}
    for c in TARGETS:
        dtypes[c] = np.float32
    raw = pd.read_csv(DATA_PATH, usecols=cols, dtype=dtypes)
    ts_sec = extract_timestamps_sec(raw)

    full_labels = {}
    for target in TARGETS:
        full_labels[target] = build_target_labels(
            raw[target].to_numpy(), ts_sec, threshold=WARNING_THRESHOLD, exclude_bump_pulses=True
        )

    split_truth = {}
    for split_name, (s, e) in splits.items():
        split_truth[split_name] = {
            "ts_sec": ts_sec[s:e],
            "active": {t: full_labels[t]["active"][s:e] for t in TARGETS},
        }
    return ts_sec, full_labels, split_truth


def refresh_split_labels(df, full_labels):
    row_idx = df["row_idx"].to_numpy()
    out = {}
    for target in TARGETS:
        lb = full_labels[target]
        out[target] = {
            "y": lb["y_future"][row_idx].astype(np.int8),
            "already": lb["already_above"][row_idx].astype(np.int8),
        }
    return out


def build_threshold_grid(probs):
    fixed = np.linspace(0.05, 0.99, 95)
    high = np.quantile(probs, np.linspace(0.90, 0.9999, 100))
    return np.sort(np.unique(np.clip(np.concatenate([fixed, high]), 0.001, 0.999999)))


def _score_key(m):
    rec_pre = m["early_recall_pre"] if m["early_recall_pre"] is not None else -1.0
    rec_36 = m["early_recall_3_to_6m"] if m["early_recall_3_to_6m"] is not None else -1.0
    prec = m["early_precision"] if m["early_precision"] is not None else 0.0
    return (rec_pre, rec_36, prec, -m["false_alarms_per_day"])


def tune_thresholds_on_val(val_probs, val_ts, true_active_1hz, ts_sec_1hz):
    grid = build_threshold_grid(val_probs)
    evals = []
    rejected_alarm_time = 0
    for thr in grid:
        alarm_ts = val_ts[val_probs >= thr]
        m = evaluate_event_alarms(alarm_ts, true_active_1hz, ts_sec_1hz, tick_step_s=10)
        if m["alarm_time_pct"] > MAX_ALARM_TIME_PCT:
            rejected_alarm_time += 1
            continue
        evals.append((float(thr), m))

    if not evals:
        high_thr = float(np.max(val_probs) + 1e-6)
        m = evaluate_event_alarms(np.array([], dtype=np.int64), true_active_1hz, ts_sec_1hz, tick_step_s=10)
        evals.append((high_thr, m))

    selected = {}
    for budget in FA_BUDGETS:
        feasible = [(thr, m) for thr, m in evals if m["false_alarms_per_day"] <= budget]
        if feasible:
            best_thr, best_m = max(feasible, key=lambda item: _score_key(item[1]))
        else:
            best_thr, best_m = min(evals, key=lambda item: item[1]["false_alarms_per_day"])
        selected[str(budget)] = {
            "threshold": best_thr,
            "val_metrics": best_m,
            "rejected_gt_10pct_alarm_time_count": rejected_alarm_time,
        }
    return selected


def compute_pr_auc(y, already, probs):
    all_auc = float(average_precision_score(y, probs)) if np.sum(y) > 0 else None
    early_mask = already == 0
    early_auc = float(average_precision_score(y[early_mask], probs[early_mask])) if np.sum(y[early_mask]) > 0 else None
    return {"pr_auc_all": all_auc, "pr_auc_early_only": early_auc}


def load_model(entry):
    if entry["model_type"] == "logreg":
        return joblib.load(entry["model_path"])
    model = XGBClassifier()
    model.load_model(entry["model_path"])
    return model


def main():
    with open(PHASE2_REPORT_PATH, "r", encoding="utf-8") as f:
        p2 = json.load(f)
    with open(os.path.join(MODELS_DIR, "metadata.json"), "r", encoding="utf-8") as f:
        registry = json.load(f)
    with open(OLD_PHASE4_PATH, "r", encoding="utf-8") as f:
        old_p4 = json.load(f)

    splits = {name: (info["start_idx"], info["end_idx"]) for name, info in p2["splits"].items()}
    ts_sec_all, full_labels, split_truth = load_clean_labels_1hz(splits)

    val_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "val.parquet"))
    test_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "test.parquet"))
    y_val_all = refresh_split_labels(val_df, full_labels)
    y_test_all = refresh_split_labels(test_df, full_labels)
    val_ts = ts_sec_all[val_df["row_idx"].to_numpy()]
    test_ts = ts_sec_all[test_df["row_idx"].to_numpy()]

    results = {}
    for target in TARGETS:
        results[target] = {}
        y_va = y_val_all[target]["y"]
        y_te = y_test_all[target]["y"]
        al_va = y_val_all[target]["already"]
        al_te = y_test_all[target]["already"]

        for run_key, entry in registry["targets"][target].items():
            feat_cols = entry["feature_columns"]
            model = load_model(entry)
            p_va = model.predict_proba(val_df[feat_cols])[:, 1]
            p_te = model.predict_proba(test_df[feat_cols])[:, 1]

            tuned = tune_thresholds_on_val(
                p_va,
                val_ts,
                split_truth["val"]["active"][target],
                split_truth["val"]["ts_sec"],
            )

            test_eval = {}
            for budget_key, t_info in tuned.items():
                thr = t_info["threshold"]
                test_eval[budget_key] = evaluate_event_alarms(
                    test_ts[p_te >= thr],
                    split_truth["test"]["active"][target],
                    split_truth["test"]["ts_sec"],
                    tick_step_s=10,
                )

            old_entry = old_p4["results"][target][run_key]
            results[target][run_key] = {
                "model_type": entry["model_type"],
                "feature_set": entry["feature_set"],
                "feature_count": len(feat_cols),
                "best_iteration": old_entry["best_iteration"],
                "model_path": entry["model_path"],
                "val_pr_auc": compute_pr_auc(y_va, al_va, p_va),
                "test_pr_auc": compute_pr_auc(y_te, al_te, p_te),
                "val_tuned": tuned,
                "test_eval": test_eval,
                "top_shap_val": old_entry["top_shap_val"],
            }
            registry["targets"][target][run_key]["thresholds"] = {
                k: v["threshold"] for k, v in tuned.items()
            }

            t2 = test_eval["2.0"]
            v2 = tuned["2.0"]["val_metrics"]
            tprec = f"{t2['early_precision']:.3f}" if t2["early_precision"] is not None else "None"
            print(
                f"{target} {run_key}: thr@2={tuned['2.0']['threshold']:.4f} "
                f"VAL(rec={v2['early_recall_pre']:.3f} fa={v2['false_alarms_per_day']:.2f} pct={v2['alarm_time_pct']:.2f}%) | "
                f"TEST(rec={t2['early_recall_pre']:.3f} 3-6m={t2['early_recall_3_to_6m']:.3f} "
                f"prec={tprec} fa={t2['false_alarms_per_day']:.2f} pct={t2['alarm_time_pct']:.2f}% "
                f"lead={t2['lead_time_s_median']} alr={t2['already_above_alarm_episodes']})"
            )

    report = {
        "test_seen_before_fix": True,
        "models_retrained": False,
        "max_episode_duration_s": MAX_EPISODE_DURATION_S,
        "max_val_alarm_time_pct": MAX_ALARM_TIME_PCT,
        "fa_budgets_per_day": list(FA_BUDGETS),
        "primary_fa_budget": 2.0,
        "results": results,
    }
    with open(OUT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    print(f"REPORT_SAVED={OUT_REPORT_PATH}")


if __name__ == "__main__":
    main()
