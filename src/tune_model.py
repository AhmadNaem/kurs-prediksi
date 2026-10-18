"""
tune_model.py
Pencarian hyperparameter XGBoost dan LightGBM (RandomizedSearchCV) dengan
TimeSeriesSplit, HANYA pada data training. Data testing tidak disentuh.

Skor yang dihasilkan di sini adalah skor PEMILIHAN hyperparameter (rata-rata MAE
dari N_SPLITS fold), bukan evaluasi akhir. Skor terbaik dari banyak kombinasi
cenderung optimistis, jadi klaim performa hanya boleh dari data testing.

Selain skor pemilihan (MAE), disimpan juga seluruh metrik (MAE, RMSE, MAPE,
akurasi) dari prediksi out-of-fold: tiap fold divalidasi oleh model yang dilatih
pada data sebelum fold itu, lalu hasil semua fold digabung.

Pemakaian:
    python tune_model.py                 # 50 iterasi, 5 fold
    python tune_model.py --n-iter 100
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from config import CLEAN_DATA_PATH, MODELS_DIR
from feature_engineering import build_lag_features, split_train_test
from evaluate import evaluate_all

N_ITER = 50          # jumlah kombinasi acak yang dicoba
N_SPLITS = 5         # jumlah fold TimeSeriesSplit
GAP = 1              # jarak antara train dan validasi (target = Close_t+1 menumpang 1 baris)
RANDOM_STATE = 42


XGB_PARAM_DIST = {
    "n_estimators": [200, 300, 500, 800, 1000],
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "reg_lambda": [0.1, 0.5, 1.0, 2.0, 5.0],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
}

LGBM_PARAM_DIST = {
    "n_estimators": [200, 300, 500, 800, 1000],
    "num_leaves": [7, 15, 31, 63],
    "max_depth": [-1, 4, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "reg_lambda": [0.1, 0.5, 1.0, 2.0, 5.0],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
}


def _make_cv(n_splits: int):
    return TimeSeriesSplit(n_splits=n_splits, gap=GAP)


def _oof_metrics(estimator_factory, params, X, y, cv):
    """Metrik lengkap dari prediksi out-of-fold (semua fold validasi digabung)."""
    ys, preds, prevs = [], [], []
    for tr, va in cv.split(X):
        model = estimator_factory(**params).fit(X.iloc[tr], y.iloc[tr])
        preds.append(model.predict(X.iloc[va]))
        ys.append(y.iloc[va].values)
        prevs.append(X.iloc[va]["Close"].values)
    return evaluate_all(np.concatenate(ys), np.concatenate(preds), np.concatenate(prevs))


def _search(estimator, param_dist, X_train, y_train, n_iter, n_splits):
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="neg_mean_absolute_error",
        cv=_make_cv(n_splits),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=False,   # model final dilatih di train_model.py
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search.best_params_, -search.best_score_


def _to_builtin(obj):
    """Ubah tipe numpy ke tipe Python biasa supaya bisa disimpan sebagai JSON."""
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Tipe tidak bisa diserialisasi: {type(obj)}")


def main(data_path=CLEAN_DATA_PATH, n_iter: int = N_ITER, n_splits: int = N_SPLITS):
    df = pd.read_csv(data_path, parse_dates=["Tanggal"])
    df = build_lag_features(df)

    # Tuning dilakukan HANYA pada data training (X_test tidak boleh disentuh
    # sampai evaluasi akhir di train_model.py)
    X_train, _, y_train, _, _, _ = split_train_test(df)
    cv = _make_cv(n_splits)

    # n_jobs=1 pada estimator karena paralelisme sudah diatur oleh RandomizedSearchCV
    xgb_factory = lambda **p: XGBRegressor(random_state=RANDOM_STATE, n_jobs=1, **p)
    lgbm_factory = lambda **p: LGBMRegressor(
        random_state=RANDOM_STATE, n_jobs=1, verbose=-1,
        subsample_freq=1,   # tanpa ini parameter `subsample` tidak berpengaruh di LightGBM
        **p,
    )

    print(f"=== Tuning XGBoost ({n_iter} iterasi x {n_splits} fold) ===")
    xgb_params, xgb_mae = _search(xgb_factory(), XGB_PARAM_DIST, X_train, y_train, n_iter, n_splits)
    print("Best params XGBoost:", xgb_params)
    print("CV MAE terbaik:", round(xgb_mae, 4))

    print(f"\n=== Tuning LightGBM ({n_iter} iterasi x {n_splits} fold) ===")
    lgbm_params, lgbm_mae = _search(lgbm_factory(), LGBM_PARAM_DIST, X_train, y_train, n_iter, n_splits)
    print("Best params LightGBM:", lgbm_params)
    print("CV MAE terbaik:", round(lgbm_mae, 4))

    # Metrik lengkap dari prediksi out-of-fold dengan parameter terbaik
    xgb_cv = _oof_metrics(xgb_factory, xgb_params, X_train, y_train, cv)
    lgbm_cv = _oof_metrics(lgbm_factory, lgbm_params, X_train, y_train, cv)
    print("\nMetrik validasi (out-of-fold):")
    print("  XGBoost :", xgb_cv)
    print("  LightGBM:", lgbm_cv)

    result = {
        "XGBoost": {"params": xgb_params, "cv_mae": round(xgb_mae, 4), "cv_metrics": xgb_cv},
        "LightGBM": {"params": lgbm_params, "cv_mae": round(lgbm_mae, 4), "cv_metrics": lgbm_cv},
        "config": {"n_iter": n_iter, "n_splits": n_splits, "gap": GAP,
                   "random_state": RANDOM_STATE},
    }

    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / "best_params.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2, default=_to_builtin)
    print(f"\nParameter terbaik disimpan ke {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tuning hyperparameter XGBoost & LightGBM")
    parser.add_argument("--n-iter", type=int, default=N_ITER)
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    args = parser.parse_args()
    main(n_iter=args.n_iter, n_splits=args.n_splits)
