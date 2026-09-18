"""
train_model.py
Pelatihan model XGBoost & LightGBM — sesuai Proposal BAB III.E.3-5
dan alur Flowchart Sistem (Gambar 5): Training paralel -> Prediksi -> Evaluasi

Menghasilkan:
    ../models/xgboost_model.pkl
    ../models/lightgbm_model.pkl
    ../models/metrics.json   (dipakai halaman "Perbandingan Model")
"""

import json
import os
import joblib
import pandas as pd
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from feature_engineering import build_lag_features, split_train_test, FEATURE_COLUMNS
from evaluate import evaluate_all

# Parameter default (dipakai kalau belum pernah menjalankan tune_model.py)
DEFAULT_XGB_PARAMS = dict(
    n_estimators=500, max_depth=4, learning_rate=0.05,
    reg_lambda=1.0, random_state=42,
)
DEFAULT_LGBM_PARAMS = dict(
    n_estimators=500, num_leaves=15, learning_rate=0.05,
    reg_lambda=1.0, random_state=42, verbose=-1,
)


def load_best_params(models_dir: str):
    """Memuat hasil tune_model.py jika ada; kalau tidak, pakai default."""
    path = f"{models_dir}/best_params.json"
    xgb_params, lgbm_params = dict(DEFAULT_XGB_PARAMS), dict(DEFAULT_LGBM_PARAMS)

    if os.path.exists(path):
        with open(path) as f:
            best = json.load(f)
        xgb_params.update(best.get("XGBoost", {}).get("params", {}))
        lgbm_params.update(best.get("LightGBM", {}).get("params", {}))
        lgbm_params["verbose"] = -1
        print("Memakai parameter hasil tuning dari best_params.json")
    else:
        print("best_params.json tidak ditemukan, memakai parameter default. "
              "Jalankan tune_model.py dulu untuk hasil yang lebih optimal.")

    return xgb_params, lgbm_params


def train_and_evaluate(data_path: str, models_dir: str = "../models"):
    df = pd.read_csv(data_path, parse_dates=["Tanggal"])
    df = build_lag_features(df)

    X_train, X_test, y_train, y_test, _, test_dates = split_train_test(df)

    xgb_params, lgbm_params = load_best_params(models_dir)

    # ----- XGBoost -----
    xgb_model = XGBRegressor(**xgb_params)
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    xgb_metrics = evaluate_all(y_test, xgb_pred)

    # ----- LightGBM -----
    lgbm_model = LGBMRegressor(**lgbm_params)
    lgbm_model.fit(X_train, y_train)
    lgbm_pred = lgbm_model.predict(X_test)
    lgbm_metrics = evaluate_all(y_test, lgbm_pred)

    # ----- Simpan model -----
    joblib.dump(xgb_model, f"{models_dir}/xgboost_model.pkl")
    joblib.dump(lgbm_model, f"{models_dir}/lightgbm_model.pkl")

    # ----- Simpan hasil evaluasi & histori prediksi untuk grafik -----
    result = {
        "metrics": {
            "XGBoost": xgb_metrics,
            "LightGBM": lgbm_metrics,
        },
        "history": {
            "tanggal": test_dates.dt.strftime("%Y-%m-%d").tolist(),
            "aktual": y_test.tolist(),
            "prediksi_xgboost": xgb_pred.tolist(),
            "prediksi_lightgbm": lgbm_pred.tolist(),
        },
        "features": FEATURE_COLUMNS,
    }

    with open(f"{models_dir}/metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    print("XGBoost :", xgb_metrics)
    print("LightGBM:", lgbm_metrics)
    return result


if __name__ == "__main__":
    train_and_evaluate("../data/usdidr_clean.csv")
