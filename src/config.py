import os
from urllib.parse import quote_plus
from dotenv import load_dotenv

load_dotenv()


def _optional_float(name):
    val = os.getenv(name, "").strip()
    if not val:
        return None
    return float(val)


def get_settings():
    host = os.getenv("MYSQL_HOST", "127.0.0.1")
    port = int(os.getenv("MYSQL_PORT", "3306"))
    database = os.getenv("MYSQL_DATABASE", "methane_ews")
    user = os.getenv("MYSQL_USER", "")
    password = os.getenv("MYSQL_PASSWORD", "")
    dsn = (
        f"mysql+pymysql://{quote_plus(user)}:{quote_plus(password)}"
        f"@{host}:{port}/{database}?charset=utf8mb4"
    )
    overrides = {}
    for target in ("MM263", "MM264", "MM256"):
        v = _optional_float(f"THRESHOLD_{target}")
        if v is not None:
            overrides[target] = v

    return {
        "mysql_host": host,
        "mysql_port": port,
        "mysql_database": database,
        "mysql_user": user,
        "mysql_dsn": dsn,
        "model_variant": os.getenv("MODEL_VARIANT", "xgboost_no_cutter"),
        "threshold_budget": os.getenv("THRESHOLD_BUDGET", "2.0"),
        "threshold_overrides": overrides,
        "warning_threshold": float(os.getenv("WARNING_THRESHOLD", "1.0")),
        "alert_merge_gap_s": int(os.getenv("ALERT_MERGE_GAP_S", "300")),
        "alert_max_duration_s": int(os.getenv("ALERT_MAX_DURATION_S", "600")),
        "top_shap_k": int(os.getenv("TOP_SHAP_K", "5")),
        "api_host": os.getenv("API_HOST", "127.0.0.1"),
        "api_port": int(os.getenv("API_PORT", "8000")),
    }
