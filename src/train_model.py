"""
train_model.py
"""

import json
import os
import joblib
import pandas as pd
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from feature_engineering import build_lag_features, split_train_test, FEATURE_COLUMNS
from evaluate import evaluate_all

DEFAULT_XGB_PARAMS = dict(
    n_estimators=500, max_depth=4, learning_rate=0.05,
    reg_lambda=1.0, random_state=42,
)
DEFAULT_LGBM_PARAMS = dict(
    n_estimators=500, num_leaves=15, learning_rate=0.05,
    reg_lambda=1.0, random_state=42, verbose=-1,
)


def load_best_params(models_dir: str):
    """Memuat hasil tune_model.py (parameter + skor validasi CV) jika ada."""
    path = f"{models_dir}/best_params.json"
    xgb_params, lgbm_params = dict(DEFAULT_XGB_PARAMS), dict(DEFAULT_LGBM_PARAMS)
    xgb_cv_mae, lgbm_cv_mae = None, None

    if os.path.exists(path):
        with open(path) as f:
            best = json.load(f)
        xgb_params.update(best.get("XGBoost", {}).get("params", {}))
        lgbm_params.update(best.get("LightGBM", {}).get("params", {}))
        lgbm_params["verbose"] = -1
        xgb_cv_mae = best.get("XGBoost", {}).get("cv_mae")
        lgbm_cv_mae = best.get("LightGBM", {}).get("cv_mae")
        print("Memakai parameter hasil tuning dari best_params.json")
    else:
        print("best_params.json tidak ditemukan, memakai parameter default. "
              "Jalankan tune_model.py dulu untuk hasil validasi yang lengkap.")

    return xgb_params, lgbm_params, xgb_cv_mae, lgbm_cv_mae


def train_and_evaluate(data_path: str, models_dir: str = "../models"):
    df = pd.read_csv(data_path, parse_dates=["Tanggal"])
    df = build_lag_features(df)

    # Training = 80% (data lama), Testing = 20% terakhir (data terbaru,
    # sama sekali tidak disentuh sampai evaluasi akhir)
    X_train, X_test, y_train, y_test, train_dates, test_dates = split_train_test(df)

    print(f"Pembagian data: Training={len(X_train)} baris "
          f"({train_dates.min().date()} s.d. {train_dates.max().date()}), "
          f"Testing={len(X_test)} baris "
          f"({test_dates.min().date()} s.d. {test_dates.max().date()})")
    print()

    xgb_params, lgbm_params, xgb_cv_mae, lgbm_cv_mae = load_best_params(models_dir)

    # ----- XGBoost -----
    xgb_model = XGBRegressor(**xgb_params)
    xgb_model.fit(X_train, y_train)
    xgb_pred_train = xgb_model.predict(X_train)
    xgb_pred_test = xgb_model.predict(X_test)
    xgb_metrics = {
        "Training": evaluate_all(y_train, xgb_pred_train),
        "Validation_CV": {"MAE": round(xgb_cv_mae, 4) if xgb_cv_mae else None,
                           "keterangan": "Rata-rata MAE dari 5-fold TimeSeriesSplit "
                                         "cross-validation saat pencarian parameter "
                                         "(tune_model.py), dihitung di dalam data "
                                         "training -- bukan angka final."},
        "Testing": evaluate_all(y_test, xgb_pred_test),
    }

    # ----- LightGBM -----
    lgbm_model = LGBMRegressor(**lgbm_params)
    lgbm_model.fit(X_train, y_train)
    lgbm_pred_train = lgbm_model.predict(X_train)
    lgbm_pred_test = lgbm_model.predict(X_test)
    lgbm_metrics = {
        "Training": evaluate_all(y_train, lgbm_pred_train),
        "Validation_CV": {"MAE": round(lgbm_cv_mae, 4) if lgbm_cv_mae else None,
                           "keterangan": "Rata-rata MAE dari 5-fold TimeSeriesSplit "
                                         "cross-validation saat pencarian parameter "
                                         "(tune_model.py), dihitung di dalam data "
                                         "training -- bukan angka final."},
        "Testing": evaluate_all(y_test, lgbm_pred_test),
    }

    # ----- Simpan model -----
    joblib.dump(xgb_model, f"{models_dir}/xgboost_model.pkl")
    joblib.dump(lgbm_model, f"{models_dir}/lightgbm_model.pkl")

    result = {
        "metrics": {"XGBoost": xgb_metrics, "LightGBM": lgbm_metrics},
        "data_split": {
            "training": {"jumlah": len(X_train), "dari": str(train_dates.min().date()), "sampai": str(train_dates.max().date())},
            "testing": {"jumlah": len(X_test), "dari": str(test_dates.min().date()), "sampai": str(test_dates.max().date())},
            "catatan_validasi": "Validasi dilakukan lewat 5-fold TimeSeriesSplit "
                                 "cross-validation DI DALAM data training saat "
                                 "tuning (tune_model.py), bukan blok data terpisah -- "
                                 "supaya seluruh rentang harga training (termasuk "
                                 "data terbaru/tertinggi) tetap ikut dipelajari model "
                                 "final.",
        },
        "history": {
            "tanggal": test_dates.dt.strftime("%Y-%m-%d").tolist(),
            "aktual": y_test.tolist(),
            "prediksi_xgboost": xgb_pred_test.tolist(),
            "prediksi_lightgbm": lgbm_pred_test.tolist(),
        },
        "features": FEATURE_COLUMNS,
    }

    with open(f"{models_dir}/metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    print("=" * 78)
    print(f"{'Model':<10}{'Tahap':<16}{'MAE':>10}{'RMSE':>10}{'MAPE':>10}")
    print("-" * 78)
    for model_name, metrics in [("XGBoost", xgb_metrics), ("LightGBM", lgbm_metrics)]:
        m = metrics["Training"]
        print(f"{model_name:<10}{'Training':<16}{m['MAE']:>10}{m['RMSE']:>10}{m['MAPE']:>9}%")
        cv = metrics["Validation_CV"]["MAE"]
        print(f"{model_name:<10}{'Validation(CV)':<16}{cv:>10}{'':>10}{'':>10}")
        m = metrics["Testing"]
        print(f"{model_name:<10}{'Testing':<16}{m['MAE']:>10}{m['RMSE']:>10}{m['MAPE']:>9}%")
        print("-" * 78)
    print("=" * 78)

    return result


if __name__ == "__main__":
    train_and_evaluate("../data/usdidr_clean.csv")
