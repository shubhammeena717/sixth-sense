# Methane Early Warning System (Prototype)

A portfolio prototype for forecasting methane threshold crossings (`>= 1.0% CH4`) **3 to 6 minutes ahead** at three underground longwall coal mine sensors (`MM263`, `MM264`, `MM256`). Conventional threshold alarms only react after methane has already crossed the safe limit; this system predicts crossings early while tracking false alarms per day, warning lead time, and SHAP score contributions.

> **Prototype warning:** This system is **not** a certified mine safety system and must never replace approved underground gas monitoring, ventilation, or power-cutoff interlocks.

## Problem

- **Targets:** `MM263`, `MM264`, `MM256` (documented `MM-2PWk` switching-off meters: warning `W = 1.0% CH4`, alarm `A = 1.5% CH4`).
- **Task:** At time `t`, predict whether methane will reach `>= 1.0% CH4` at any second in `[t + 180 s, t + 360 s]`, using only past and current sensor readings.
- **Evaluation:** Event-level metrics (5-minute merge gap, alerts split every 10 minutes), separating true **early warnings** from **already-above-threshold** alerts, against the reactive `>= 1.0%` baseline.

## Architecture

```mermaid
flowchart LR
    CSV["Mendeley 1 Hz CSV (replay)"] --> Client["Replay client (unique run_id)"]
    Client --> API["FastAPI service (port 18000)"]
    API --> Feat["Shared causal features (src/features.py)"]
    Feat --> Models["Frozen XGBoost no-cutter models + SHAP"]
    API --> DB["MySQL 8.4 (runs, readings, predictions, alerts)"]
    API --> UI["Streamlit dashboard (port 8501)"]
    DB --> UI
```

## Dataset Credit

- **Title:** *Methane* (version 1, published `2021-09-29`)
- **Contributors:** Marek Sikora, Łukasz Wróbel (Silesian University of Technology)
- **Dataset owner:** Michał Kozielski
- **Identifier:** Mendeley Data DOI `10.17632/yd7vw4c5mk.1` — https://data.mendeley.com/datasets/yd7vw4c5mk/1
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Scale:** `9,199,930` rows × `34` columns (`6` time columns + `28` sensors), `1 Hz`, `2014-03-02 00:00:00` to `2014-06-16 12:32:09` (`106.52` days), `1` gap of `3,600 s` (`2014-03-30 01:59:59` → `03:00:00`, DST spring-forward).
- Raw data files are excluded from Git via `.gitignore` (`data/`).

## Setup and Run (Without Docker)

Docker files are included below but are **untested** on this machine (WSL update fails). Tested setup uses Python `3.14.4` and MySQL `8.4` directly on Windows.

1. Create a virtual environment and install pinned dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Place the extracted dataset (`methane_data.csv`, `attribute_information.txt`, `plots.pdf`) in `./data`.
3. Create the MySQL database and user (replace `your_password`):

```sql
CREATE DATABASE IF NOT EXISTS methane_ews;
CREATE USER IF NOT EXISTS 'ews'@'127.0.0.1' IDENTIFIED BY 'your_password';
GRANT ALL PRIVILEGES ON methane_ews.* TO 'ews'@'127.0.0.1';
FLUSH PRIVILEGES;
```

4. Copy `.env.example` to `.env` and fill in your MySQL credentials (never commit `.env`).
5. Run the pipeline and tests:

```powershell
python -m src.data_audit
python -m src.build_dataset
python -m src.baseline
python -m src.train_models
python -m src.retune_thresholds
python -m src.init_db
python -m pytest tests\ -v
```

6. Start the live stack in three PowerShell terminals (API uses port `18000` because port `8000` returned Windows `WinError 10013` on this machine):

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 18000
python -m streamlit run src\dashboard.py
python -m src.replay_client --url http://127.0.0.1:18000 --target MM264 --speed 5
```

## Docker (Untested)

`Dockerfile`, `docker-compose.yml`, and `.dockerignore` are provided for API, dashboard, and MySQL (`8.4`). They are **untested** because Docker/WSL could not run on this machine:

```powershell
docker compose up --build
```

## Results Against Baseline (Test Set, `@2.0` Validation FA/day Budget)

All numbers come from `reports/phase3_baseline.json` and `reports/phase4_models_fixed.json` (`test` span: `2014-05-26 06:25:44` → `2014-06-16 12:32:09`, `21.25` days; clean events: `MM263 = 14`, `MM264 = 89`, `MM256 = 100`).

Deployed model (`xgboost_no_cutter` at `@2.0` validation budget) on the test set:
- `MM263`: early recall `0.286`, early recall (3–6m) `0.286`, `0.66` false alarms/day.
- `MM264`: early recall `0.899`, early recall (3–6m) `0.697`, `6.16` false alarms/day.
- `MM256`: early recall `0.320`, early recall (3–6m) `0.240`, `3.76` false alarms/day.

| Sensor | Model | PR-AUC (early) | Early Recall | Early Recall (3–6m) | Early Precision | False Alarms / Day | Alarm Time (%) | Median Lead (s) | Already-Above Alerts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MM263` | Reactive baseline (`>=1.0%`) | — | `0.000` | `0.000` | — | `0.00` | `0.23%` | — | `17` |
| `MM263` | **`xgboost_no_cutter`** (deployed) | `0.117` | `0.286` | `0.286` | `0.176` | `0.66` | `0.32%` | `333.5` | `5` |
| `MM263` | `xgboost_all` | `0.093` | `0.571` | `0.429` | `0.121` | `2.73` | `1.21%` | `337.0` | `3` |
| `MM263` | `logreg_no_cutter` | `0.068` | `0.500` | `0.286` | `0.094` | `2.73` | `1.04%` | `255.0` | `7` |
| `MM263` | `logreg_all` | `0.062` | `0.429` | `0.214` | `0.079` | `2.73` | `0.91%` | `186.0` | `7` |
| `MM264` | Reactive baseline (`>=1.0%`) | — | `0.000` | `0.000` | — | `0.00` | `2.48%` | — | `142` |
| `MM264` | **`xgboost_no_cutter`** (deployed) | `0.460` | `0.899` | `0.697` | `0.376` | `6.16` | `7.80%` | `336.0` | `91` |
| `MM264` | `xgboost_all` | `0.488` | `0.910` | `0.663` | `0.392` | `5.98` | `7.69%` | `341.0` | `89` |
| `MM264` | `logreg_no_cutter` | `0.343` | `0.876` | `0.685` | `0.290` | `9.55` | `9.49%` | `351.0` | `92` |
| `MM264` | `logreg_all` | `0.337` | `0.888` | `0.697` | `0.276` | `10.12` | `9.90%` | `351.0` | `92` |
| `MM256` | Reactive baseline (`>=1.0%`) | — | `0.000` | `0.000` | — | `0.00` | `3.01%` | — | `162` |
| `MM256` | **`xgboost_no_cutter`** (deployed) | `0.284` | `0.320` | `0.240` | `0.279` | `3.76` | `2.94%` | `326.5` | `50` |
| `MM256` | `xgboost_all` | `0.322` | `0.300` | `0.210` | `0.329` | `2.68` | `2.77%` | `316.5` | `52` |
| `MM256` | `logreg_no_cutter` | `0.202` | `0.270` | `0.220` | `0.226` | `4.19` | `3.36%` | `309.0` | `79` |
| `MM256` | `logreg_all` | `0.211` | `0.260` | `0.200` | `0.258` | `3.11` | `3.08%` | `310.0` | `76` |

- **Early Recall (`early_recall_pre`):** Fraction of clean events with at least one early-warning tick (`current < 1.0%`) in `[ev_start - 360 s, ev_start)` (0 to 6 minutes before event start), as computed in `src/evaluate.py`.
- **Early Recall (3–6m) (`early_recall_3_to_6m`):** Fraction of clean events with at least one early-warning tick (`current < 1.0%`) in `[ev_start - 360 s, ev_start - 180 s]` (3 to 6 minutes before event start), as computed in `src/evaluate.py`.

## Live Replay Parity (`reports/phase5_replay.json`)

- **Max live vs batch feature difference:** `0.0` (`0` NaN mismatches)
- **Max live vs batch probability difference:** `0.0`
- **Latency (1 Hz budget = `1,000 ms`):** mean `223.29 ms`, p95 `444.02 ms`, max `687.57 ms`

## Key Design Decisions

- **Causal features only:** `src/features.py` is shared verbatim by training and live inference. Windows reset across time gaps (including the DST jump), and missing/faulty signals (`AMP* == -255`, climate zero dropouts, drainage offline span, suspect `MM* < 0%` or `> 5%`) are masked to `NaN` with indicator columns—never filled with future values.
- **Chronological splits with purge gaps:** `60% / 20% / 20%` (`train: 63.93 d`, `val: 21.30 d`, `test: 21.25 d`) separated by `1,800 s` purge gaps (`> 900 s` lookback `+ 360 s` horizon).
- **Exact 1 Hz labels, 10 s feature cadence:** Labels are evaluated at every 1 Hz second so brief `4–8 s` spikes are never missed; features are sampled every `10 s` for tractable training.
- **Cutter-loader ablation:** `xgboost_no_cutter` (`160` features) is deployed over `xgboost_all` (`176` features) to avoid relying on shearer signals that react to high-methane power cut-offs (`>= 1.5%`).
- **Run isolation:** Every replay starts a unique `run_id` via `POST /runs/start`, resets rolling history, stores old runs in MySQL without overwriting them, and rejects late readings from ended runs with HTTP `409`.
- **Non-causal explanations:** Dashboard SHAP descriptions explain how inputs moved the model score, never as physical causes.

## The Always-On Alarm Bug (and Fix)

- **How it showed up:** In the first Phase 4 evaluation (`reports/phase4_models.json`), XGBoost validation tuning on `MM264` and `MM256` picked `thr = 0.050`. That kept the alarm on almost continuously across the entire 21-day split. Because the original evaluator merged all ticks separated by `<= 300 s` into one episode, the always-on stream collapsed into **`1` giant episode** and falsely reported **`early_recall = 1.000`, `precision = 1.000`, `false_alarms_per_day = 0.00`**.
- **How it was fixed:** The original commit (`0b2a341`) was preserved for auditability. `src/evaluate.py` was updated to split any alarm staying on for `> 10 minutes` (`600 s`) into a new alert episode evaluated independently, report `alarm_time_pct`, and reject any validation threshold with `alarm_time_pct > 10%`. Frozen models were re-tuned on validation only (`reports/phase4_models_fixed.json`), and `tests/test_evaluate.py::test_always_on_alarm_splits_every_10_minutes` guards against regression.

## Known Limitations

1. **Weak early recall on `MM263` (`0.286`) and `MM256` (`0.320`):** Deployed `xgboost_no_cutter` misses most crossings on those two sensors; validation for `MM263` contained only `7` events.
2. **False alarms exceed the validation target on test:** Because the test period is 3–4× more active than validation, `val_fa <= 2.0/day` rose to `6.16/day` on `MM264` and `3.76/day` on `MM256`.
3. **Test set was seen before the evaluator fix:** Models were kept frozen (not retrained), but threshold evaluation was re-run after inspecting the buggy initial test output.
4. **Monthly bump tests removed:** `4` confirmed morning calibration/bump-test pulses per sensor (`MM263`: `666` active rows, `MM264`: `374` rows, `MM256`: `399` rows) were excluded from labels and evaluation.
5. **Risk score is not a calibrated probability:** Models use class-imbalance weighting (`scale_pos_weight` / `class_weight="balanced"`), so scores rank risk rather than representing true event probabilities.
6. **LSTM not tried:** Skipped in favor of simpler interpretable baselines and XGBoost.
7. **Not a safety system:** Prototype for portfolio and research use only.
