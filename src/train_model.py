"""
train_model.py
Melatih XGBoost dan LightGBM pada data training, lalu mengevaluasi pada tiap
proses: Training, Validasi (CV hasil tuning), dan Testing.

Urutan: preprocessing.py -> tune_model.py -> train_model.py -> app.py
(tune_model.py opsional; tanpa itu dipakai parameter default.)
"""

import json

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from config import CLEAN_DATA_PATH, MODELS_DIR
from feature_engineering import build_lag_features, split_train_test, FEATURE_COLUMNS
from evaluate import evaluate_all, proporsi_hari_naik

DEFAULT_XGB_PARAMS = dict(
    n_estimators=500, max_depth=4, learning_rate=0.05,
    reg_lambda=1.0, random_state=42,
)
DEFAULT_LGBM_PARAMS = dict(
    n_estimators=500, num_leaves=15, learning_rate=0.05,
    reg_lambda=1.0, random_state=42, verbose=-1,
    subsample_freq=1,   # supaya `subsample` (jika dipakai) benar-benar berpengaruh
)

CATATAN_SPLIT = (
    "Pembagian kronologis 80/20 tanpa pengacakan. Pemilihan hyperparameter memakai "
    "TimeSeriesSplit CV di dalam data training; data testing tidak dipakai untuk tuning."
)


def load_best_params(models_dir=MODELS_DIR):
    """Memuat hasil tune_model.py jika ada.
    Mengembalikan (xgb_params, lgbm_params, info_tuning). info_tuning = None
    kalau belum pernah tuning."""
    path = models_dir / "best_params.json"
    xgb_params, lgbm_params = dict(DEFAULT_XGB_PARAMS), dict(DEFAULT_LGBM_PARAMS)
    info = None

    if path.exists():
        with open(path) as f:
            best = json.load(f)
        xgb_params.update(best.get("XGBoost", {}).get("params", {}))
        lgbm_params.update(best.get("LightGBM", {}).get("params", {}))
        info = best
        print("Memakai parameter hasil tuning dari best_params.json")
    else:
        print("best_params.json tidak ditemukan, memakai parameter default. "
              "Jalankan tune_model.py dulu untuk memakai hasil tuning.")

    return xgb_params, lgbm_params, info


def _cv_metrics(info, nama):
    """Metrik validasi (out-of-fold) dari tune_model.py, atau None kalau belum
    ada (belum tuning, atau best_params.json masih format lama)."""
    if not info or nama not in info:
        return None
    return info[nama].get("cv_metrics")


def _fmt(v, lebar=10, desimal=2):
    return f"{'-':>{lebar}}" if v is None else f"{v:>{lebar}.{desimal}f}"


def train_and_evaluate(data_path=CLEAN_DATA_PATH, models_dir=MODELS_DIR):
    models_dir.mkdir(exist_ok=True)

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

    xgb_params, lgbm_params, tuning = load_best_params(models_dir)
    models = {
        "XGBoost": XGBRegressor(**xgb_params),
        "LightGBM": LGBMRegressor(**lgbm_params),
    }
    for model in models.values():
        model.fit(X_train, y_train)

    close_train, close_test = X_train["Close"].values, X_test["Close"].values

    metrics, pred_test = {}, {}
    for nama, model in models.items():
        pred_test[nama] = model.predict(X_test)
        metrics[nama] = {
            "Training": evaluate_all(y_train, model.predict(X_train), close_train),
            "Tuning_CV": _cv_metrics(tuning, nama),
            "Testing": evaluate_all(y_test, pred_test[nama], close_test),
        }

    # ----- Simpan model -----
    joblib.dump(models["XGBoost"], models_dir / "xgboost_model.pkl")
    joblib.dump(models["LightGBM"], models_dir / "lightgbm_model.pkl")

    result = {
        "metrics": metrics,
        "base_rate_naik": proporsi_hari_naik(y_test, close_test),
        "data_split": {
            "training": {"jumlah": len(X_train), "dari": str(train_dates.min().date()), "sampai": str(train_dates.max().date())},
            "testing": {"jumlah": len(X_test), "dari": str(test_dates.min().date()), "sampai": str(test_dates.max().date())},
            "catatan": CATATAN_SPLIT,
        },
        "params": {"XGBoost": xgb_params, "LightGBM": lgbm_params},
        "history": {
            "tanggal": test_dates.dt.strftime("%Y-%m-%d").tolist(),
            "aktual": y_test.tolist(),
            "prediksi_xgboost": pred_test["XGBoost"].tolist(),
            "prediksi_lightgbm": pred_test["LightGBM"].tolist(),
        },
        "features": FEATURE_COLUMNS,
    }

    with open(models_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))

    # ----- Ringkasan di terminal -----
    print("=" * 94)
    print(f"{'Model':<10}{'Proses':<14}{'MAE':>10}{'RMSE':>10}{'MAPE%':>9}{'Akurasi%':>10}{'±0.5%':>9}{'Arah%':>9}")
    print("-" * 94)
    for nama in ("XGBoost", "LightGBM"):
        for kunci, label in (("Training", "Training"), ("Tuning_CV", "Validasi (CV)"), ("Testing", "Testing")):
            m = metrics[nama][kunci]
            if m is None:
                print(f"{nama:<10}{label:<14}{'(belum ada, jalankan tune_model.py)':>50}")
                continue
            print(f"{nama:<10}{label:<14}{_fmt(m['MAE'])}{_fmt(m['RMSE'])}{_fmt(m['MAPE'], 9, 4)}"
                  f"{_fmt(m['Akurasi'], 10, 3)}{_fmt(m['Akurasi_Toleransi'], 9, 1)}{_fmt(m['Akurasi_Arah'], 9, 1)}")
        print("-" * 94)
    print(f"Proporsi hari naik di data testing: {result['base_rate_naik']}% "
          f"(akurasi arah ~50% setara tebakan acak)")
    print("=" * 94)

    return result


if __name__ == "__main__":
    train_and_evaluate()
