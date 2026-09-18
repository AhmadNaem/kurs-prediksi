"""
tune_model.py
Hyperparameter tuning untuk XGBoost & LightGBM pada prediksi kurs USD/IDR.

Menggunakan RandomizedSearchCV + TimeSeriesSplit, karena data bersifat
time series (tidak boleh diacak sembarangan seperti KFold biasa —
data masa depan tidak boleh "bocor" ke proses training).

Output:
    ../models/best_params.json  -> parameter terbaik untuk kedua model
"""

import json
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from feature_engineering import build_lag_features, split_train_test

N_ITER = 30          # jumlah kombinasi acak yang dicoba (naikkan jika waktu memungkinkan)
N_SPLITS = 5         # jumlah fold TimeSeriesSplit
RANDOM_STATE = 42


def tune_xgboost(X_train, y_train):
    param_dist = {
        "n_estimators": [200, 300, 500, 800, 1000],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "reg_lambda": [0.1, 0.5, 1.0, 2.0, 5.0],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    }

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)

    search = RandomizedSearchCV(
        estimator=XGBRegressor(random_state=RANDOM_STATE),
        param_distributions=param_dist,
        n_iter=N_ITER,
        scoring="neg_mean_absolute_error",
        cv=tscv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search.best_params_, -search.best_score_


def tune_lightgbm(X_train, y_train):
    param_dist = {
        "n_estimators": [200, 300, 500, 800, 1000],
        "num_leaves": [7, 15, 31, 63],
        "max_depth": [-1, 4, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "reg_lambda": [0.1, 0.5, 1.0, 2.0, 5.0],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    }

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)

    search = RandomizedSearchCV(
        estimator=LGBMRegressor(random_state=RANDOM_STATE, verbose=-1),
        param_distributions=param_dist,
        n_iter=N_ITER,
        scoring="neg_mean_absolute_error",
        cv=tscv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search.best_params_, -search.best_score_


def main(data_path: str = "../data/usdidr_clean.csv"):
    df = pd.read_csv(data_path, parse_dates=["Tanggal"])
    df = build_lag_features(df)

    # Tuning dilakukan HANYA pada data training (X_test tidak boleh disentuh
    # sampai evaluasi akhir di train_model.py)
    X_train, X_test, y_train, y_test, _, _ = split_train_test(df)

    print("=== Tuning XGBoost ===")
    xgb_params, xgb_mae = tune_xgboost(X_train, y_train)
    print("Best params XGBoost:", xgb_params)
    print("CV MAE terbaik:", round(xgb_mae, 4))

    print("\n=== Tuning LightGBM ===")
    lgbm_params, lgbm_mae = tune_lightgbm(X_train, y_train)
    print("Best params LightGBM:", lgbm_params)
    print("CV MAE terbaik:", round(lgbm_mae, 4))

    result = {
        "XGBoost": {"params": xgb_params, "cv_mae": round(xgb_mae, 4)},
        "LightGBM": {"params": lgbm_params, "cv_mae": round(lgbm_mae, 4)},
    }

    with open("../models/best_params.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\nParameter terbaik disimpan ke ../models/best_params.json")


if __name__ == "__main__":
    main()
