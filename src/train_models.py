import json
import os
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.evaluate import evaluate_event_alarms
from src.features import (
    TARGETS,
    TIME_COLS,
    WARNING_THRESHOLD,
    extract_timestamps_sec,
    get_feature_columns,
    get_power_reactive_features,
)
from src.labels import build_target_labels

DATA_PATH = os.path.join("data", "methane_data.csv")
PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = "models"
PHASE2_REPORT_PATH = os.path.join("reports", "phase2_report.json")
OUT_REPORT_PATH = os.path.join("reports", "phase4_models.json")
FA_BUDGETS = (0.5, 1.0, 2.0)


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
            "early": lb["early_warning_pos"][row_idx].astype(np.int8),
        }
    return out


def build_threshold_grid(probs):
    fixed = np.linspace(0.05, 0.99, 95)
    high = np.quantile(probs, np.linspace(0.95, 0.9999, 80))
    grid = np.unique(np.clip(np.concatenate([fixed, high]), 0.001, 0.999999))
    return np.sort(grid)


def _score_key(m):
    rec_pre = m["early_recall_pre"] if m["early_recall_pre"] is not None else -1.0
    rec_36 = m["early_recall_3_to_6m"] if m["early_recall_3_to_6m"] is not None else -1.0
    prec = m["early_precision"] if m["early_precision"] is not None else 0.0
    return (rec_pre, rec_36, prec, -m["false_alarms_per_day"])


def tune_thresholds_on_val(val_probs, val_ts, true_active_1hz, ts_sec_1hz, budgets=FA_BUDGETS):
    grid = build_threshold_grid(val_probs)
    evals = []
    for thr in grid:
        alarm_ts = val_ts[val_probs >= thr]
        metrics = evaluate_event_alarms(alarm_ts, true_active_1hz, ts_sec_1hz)
        evals.append((float(thr), metrics))

    selected = {}
    for budget in budgets:
        feasible = [(thr, m) for thr, m in evals if m["false_alarms_per_day"] <= budget]
        if feasible:
            best_thr, best_m = max(feasible, key=lambda item: _score_key(item[1]))
        else:
            best_thr, best_m = min(evals, key=lambda item: item[1]["false_alarms_per_day"])
        selected[str(budget)] = {"threshold": best_thr, "val_metrics": best_m}
    return selected


def compute_pr_auc(y, already, probs):
    all_auc = float(average_precision_score(y, probs)) if np.sum(y) > 0 else None
    early_mask = already == 0
    y_e = y[early_mask]
    p_e = probs[early_mask]
    early_auc = float(average_precision_score(y_e, p_e)) if np.sum(y_e) > 0 else None
    return {"pr_auc_all": all_auc, "pr_auc_early_only": early_auc}


def compute_top_shap(model, x_val, y_val, feat_cols, sample_size=2000):
    rng = np.random.default_rng(42)
    pos_idx = np.flatnonzero(y_val == 1)
    neg_idx = np.flatnonzero(y_val == 0)
    n_pos = min(len(pos_idx), sample_size // 2)
    n_neg = min(len(neg_idx), sample_size - n_pos)
    pick_pos = rng.choice(pos_idx, size=n_pos, replace=False) if n_pos else np.array([], dtype=np.int64)
    pick_neg = rng.choice(neg_idx, size=n_neg, replace=False) if n_neg else np.array([], dtype=np.int64)
    pick = np.concatenate([pick_pos, pick_neg])
    x_sample = x_val.iloc[pick]
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(x_sample)
    mean_abs = np.mean(np.abs(sv), axis=0)
    order = np.argsort(-mean_abs)[:10]
    return [{"feature": feat_cols[int(i)], "mean_abs_shap": float(mean_abs[int(i)])} for i in order]


def fit_logreg(x_train, y_train):
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.2, class_weight="balanced", max_iter=500, solver="lbfgs")),
    ])
    pipe.fit(x_train, y_train)
    return pipe


def fit_xgb(x_train, y_train, x_val, y_val):
    n_pos = float(np.sum(y_train == 1))
    n_neg = float(np.sum(y_train == 0))
    spw = max(n_neg / max(n_pos, 1.0), 1.0)
    model = XGBClassifier(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_lambda=2.0,
        scale_pos_weight=spw,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    return model


def main():
    with open(PHASE2_REPORT_PATH, "r", encoding="utf-8") as f:
        p2 = json.load(f)

    splits = {name: (info["start_idx"], info["end_idx"]) for name, info in p2["splits"].items()}
    ts_sec_all, full_labels, split_truth = load_clean_labels_1hz(splits)

    train_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "train.parquet"))
    val_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "val.parquet"))
    test_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "test.parquet"))

    y_train_all = refresh_split_labels(train_df, full_labels)
    y_val_all = refresh_split_labels(val_df, full_labels)
    y_test_all = refresh_split_labels(test_df, full_labels)

    val_ts_sampled = ts_sec_all[val_df["row_idx"].to_numpy()]
    test_ts_sampled = ts_sec_all[test_df["row_idx"].to_numpy()]

    all_cols = get_feature_columns()
    power_cols = set(get_power_reactive_features())
    no_cutter_cols = [c for c in all_cols if c not in power_cols]
    feature_sets = {
        "all": all_cols,
        "no_cutter": no_cutter_cols,
    }

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_REPORT_PATH), exist_ok=True)

    results = {}
    registry = {"targets": {}}

    for target in TARGETS:
        results[target] = {}
        registry["targets"][target] = {}
        y_tr = y_train_all[target]["y"]
        y_va = y_val_all[target]["y"]
        y_te = y_test_all[target]["y"]
        al_va = y_val_all[target]["already"]
        al_te = y_test_all[target]["already"]

        for feat_name, feat_cols in feature_sets.items():
            x_tr = train_df[feat_cols]
            x_va = val_df[feat_cols]
            x_te = test_df[feat_cols]

            for model_name in ("logreg", "xgboost"):
                run_key = f"{model_name}_{feat_name}"
                if model_name == "logreg":
                    model = fit_logreg(x_tr, y_tr)
                    model_path = os.path.join(MODELS_DIR, f"{target}_{run_key}.joblib")
                    joblib.dump(model, model_path)
                    top_shap = None
                    best_iter = None
                else:
                    model = fit_xgb(x_tr, y_tr, x_va, y_va)
                    model_path = os.path.join(MODELS_DIR, f"{target}_{run_key}.json")
                    model.save_model(model_path)
                    top_shap = compute_top_shap(model, x_va, y_va, feat_cols)
                    best_iter = int(model.best_iteration)

                p_va = model.predict_proba(x_va)[:, 1]
                p_te = model.predict_proba(x_te)[:, 1]

                val_pr = compute_pr_auc(y_va, al_va, p_va)
                test_pr = compute_pr_auc(y_te, al_te, p_te)

                tuned = tune_thresholds_on_val(
                    p_va,
                    val_ts_sampled,
                    split_truth["val"]["active"][target],
                    split_truth["val"]["ts_sec"],
                )

                test_by_budget = {}
                for budget_key, entry in tuned.items():
                    thr = entry["threshold"]
                    alarm_ts_te = test_ts_sampled[p_te >= thr]
                    test_by_budget[budget_key] = evaluate_event_alarms(
                        alarm_ts_te,
                        split_truth["test"]["active"][target],
                        split_truth["test"]["ts_sec"],
                    )

                results[target][run_key] = {
                    "model_type": model_name,
                    "feature_set": feat_name,
                    "feature_count": len(feat_cols),
                    "best_iteration": best_iter,
                    "model_path": model_path,
                    "val_pr_auc": val_pr,
                    "test_pr_auc": test_pr,
                    "val_tuned": tuned,
                    "test_eval": test_by_budget,
                    "top_shap_val": top_shap,
                }
                registry["targets"][target][run_key] = {
                    "model_type": model_name,
                    "feature_set": feat_name,
                    "feature_columns": feat_cols,
                    "model_path": model_path,
                    "thresholds": {k: v["threshold"] for k, v in tuned.items()},
                }

                te2 = test_by_budget["2.0"]
                print(
                    f"{target} {run_key}: val_pr={val_pr['pr_auc_early_only']:.3f} "
                    f"test_pr={test_pr['pr_auc_early_only']:.3f} "
                    f"thr@2={tuned['2.0']['threshold']:.3f} "
                    f"test_early_rec={te2['early_recall_pre']:.3f} "
                    f"test_3_6m={te2['early_recall_3_to_6m']:.3f} "
                    f"test_prec={te2['early_precision']} "
                    f"test_fa/day={te2['false_alarms_per_day']:.2f} "
                    f"lead_med={te2['lead_time_s_median']} "
                    f"already_ep={te2['already_above_alarm_episodes']}"
                )

    report = {
        "threshold": WARNING_THRESHOLD,
        "operator": ">=",
        "bump_tests_excluded": True,
        "fa_budgets_per_day": list(FA_BUDGETS),
        "primary_fa_budget": 2.0,
        "feature_counts": {k: len(v) for k, v in feature_sets.items()},
        "results": results,
    }

    with open(OUT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    print(f"REPORT_SAVED={OUT_REPORT_PATH}")


if __name__ == "__main__":
    main()
