"""
evaluasi_tiga_proses.py
=======================
Menghitung MAE, RMSE, MAPE dan tiga ukuran akurasi untuk XGBoost dan LightGBM
pada tiga proses:

  a. Training         : model dilatih di 80% data pertama, diuji di data yang sama (in-sample)
  b. Validasi (CV)    : TimeSeriesSplit di dalam data training; prediksi semua fold
                        digabung, lalu metrik dihitung SEKALI (out-of-fold)
  c. Testing          : model dari (a) diuji di 20% data terbaru yang tidak dipakai tuning

Tiga ukuran akurasi (semuanya lewat evaluate_all):
  Akurasi            = 100% - MAPE
  Akurasi +-0,5%     = % prediksi yang meleset <= 0,5% dari nilai aktual
  Akurasi arah       = % prediksi naik/turun yang benar dibanding Close hari ini
                       (hari kurs flat diabaikan)

Pemakaian
---------
  python evaluasi_tiga_proses.py                       # tuning 50 iterasi
  python evaluasi_tiga_proses.py --n-iter 10           # tuning lebih singkat
  python evaluasi_tiga_proses.py --no-tune             # parameter default, tanpa tuning
  python evaluasi_tiga_proses.py --data usdidr_clean.csv --out hasil.csv

Google Colab
------------
  1. Upload usdidr_clean.csv dan file ini lewat panel Files.
  2. !python evaluasi_tiga_proses.py --data usdidr_clean.csv
     (xgboost, lightgbm, scikit-learn, pandas sudah tersedia di Colab.)

Kolom data yang dibutuhkan: Tanggal, Open, High, Low, Close (urut waktu).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# --------------------------------------------------------------------------- #
# Konfigurasi
# --------------------------------------------------------------------------- #
FEATURES = ["Open", "High", "Low", "Close", "Lag1", "Lag2", "Lag3"]
TARGET = "Target"          # Close_t+1
TEST_SIZE = 0.20           # 20% data terbaru = testing
N_SPLITS = 5               # jumlah fold TimeSeriesSplit
GAP = 1                    # jarak train -> validasi (target = Close_t+1 menumpang 1 baris)
N_ITER = 50                # kombinasi acak pada pencarian parameter
SEED = 42
TOLERANSI_PCT = 0.5

MODELS = ("XGBoost", "LightGBM")

# Parameter tetap per model (di luar yang dicari)
BASE_PARAMS = {
    "XGBoost": dict(random_state=SEED),
    "LightGBM": dict(random_state=SEED, verbose=-1,
                     subsample_freq=1),   # tanpa ini `subsample` tidak berpengaruh
}

# Parameter default bila tidak ada tuning
DEFAULT_PARAMS = {
    "XGBoost": dict(n_estimators=500, max_depth=4, learning_rate=0.05, reg_lambda=1.0),
    "LightGBM": dict(n_estimators=500, num_leaves=15, learning_rate=0.05, reg_lambda=1.0),
}

# Ruang pencarian hyperparameter
PARAM_DIST = {
    "XGBoost": {
        "n_estimators": [200, 300, 500, 800, 1000],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "reg_lambda": [0.1, 0.5, 1.0, 2.0, 5.0],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    },
    "LightGBM": {
        "n_estimators": [200, 300, 500, 800, 1000],
        "num_leaves": [7, 15, 31, 63],
        "max_depth": [-1, 4, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "reg_lambda": [0.1, 0.5, 1.0, 2.0, 5.0],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    },
}


# --------------------------------------------------------------------------- #
# Metrik  (dipanggil sama persis oleh ketiga proses)
# --------------------------------------------------------------------------- #
def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def akurasi_mape(y_true, y_pred) -> float:
    """Akurasi = 100% - MAPE."""
    return 100.0 - mape(y_true, y_pred)


def akurasi_toleransi(y_true, y_pred, tol_pct=TOLERANSI_PCT) -> float:
    """% baris dengan |y_true - y_pred| / y_true * 100 <= tol_pct."""
    err_pct = np.abs((y_true - y_pred) / y_true) * 100
    return float(np.mean(err_pct <= tol_pct) * 100)


def akurasi_arah(y_true, y_pred, y_prev):
    """% baris yang tanda (y_pred - y_prev) sama dengan tanda (y_true - y_prev).
    y_prev = Close hari ini. Baris dengan y_true == y_prev (flat) diabaikan."""
    mask = y_true != y_prev
    if mask.sum() == 0:
        return None
    benar = np.sign(y_pred[mask] - y_prev[mask]) == np.sign(y_true[mask] - y_prev[mask])
    return float(np.mean(benar) * 100)


def evaluate_all(y_true, y_pred, y_prev) -> dict:
    """
    y_true : Close besok yang sebenarnya (kolom Target)
    y_pred : prediksi model untuk Close besok
    y_prev : Close hari ini (kolom Close)
    """
    y_true, y_pred, y_prev = (np.asarray(a, dtype=float) for a in (y_true, y_pred, y_prev))
    arah = akurasi_arah(y_true, y_pred, y_prev)
    return {
        "MAE": round(mae(y_true, y_pred), 4),
        "RMSE": round(rmse(y_true, y_pred), 4),
        "MAPE": round(mape(y_true, y_pred), 4),
        "Akurasi": round(akurasi_mape(y_true, y_pred), 4),
        "Akurasi_Toleransi": round(akurasi_toleransi(y_true, y_pred), 2),
        "Akurasi_Arah": None if arah is None else round(arah, 2),
    }


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def cari_data(path_arg):
    if path_arg:
        p = Path(path_arg)
        if not p.exists():
            sys.exit(f"File data tidak ditemukan: {p}")
        return p
    here = Path(__file__).resolve().parent
    for p in (Path("usdidr_clean.csv"), Path("data/usdidr_clean.csv"),
              here / "usdidr_clean.csv", here / "data" / "usdidr_clean.csv",
              here.parent / "data" / "usdidr_clean.csv"):
        if p.exists():
            return p
    sys.exit("usdidr_clean.csv tidak ditemukan. Berikan lokasinya: --data <path>")


def siapkan_data(path):
    """Baca CSV, buat Lag1-3 dari Close dan target Close_t+1, lalu bagi 80/20 kronologis."""
    df = pd.read_csv(path, parse_dates=["Tanggal"]).sort_values("Tanggal").reset_index(drop=True)

    for k in (1, 2, 3):
        df[f"Lag{k}"] = df["Close"].shift(k)
    df[TARGET] = df["Close"].shift(-1)
    df = df.dropna(subset=["Lag1", "Lag2", "Lag3", TARGET]).reset_index(drop=True)

    idx = int(len(df) * (1 - TEST_SIZE))
    train, test = df.iloc[:idx], df.iloc[idx:]
    return (train[FEATURES], test[FEATURES], train[TARGET], test[TARGET],
            train["Tanggal"], test["Tanggal"])


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def buat_model(nama, params, n_jobs=None):
    kwargs = {**BASE_PARAMS[nama], **params}
    if n_jobs is not None:
        kwargs["n_jobs"] = n_jobs
    return XGBRegressor(**kwargs) if nama == "XGBoost" else LGBMRegressor(**kwargs)


def cari_parameter(nama, X_train, y_train, n_iter):
    """Pencarian parameter di data training saja. Skor pemilihan = MAE rata-rata per fold."""
    search = RandomizedSearchCV(
        estimator=buat_model(nama, {}, n_jobs=1),
        param_distributions=PARAM_DIST[nama],
        n_iter=n_iter,
        scoring="neg_mean_absolute_error",
        cv=TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP),
        random_state=SEED,
        n_jobs=-1,
        refit=False,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return dict(search.best_params_), -search.best_score_


# --------------------------------------------------------------------------- #
# Tiga proses
# --------------------------------------------------------------------------- #
def proses_validasi_cv(nama, params, X_train, y_train, tanggal_train, tampil_fold=False):
    """
    b. Validasi internal: tiap fold dilatih HANYA pada baris sebelum fold itu
    (dengan jarak GAP), lalu memprediksi baris fold itu. Prediksi, nilai aktual
    dan Close hari ini dari seluruh fold digabung, lalu evaluate_all dipanggil
    SEKALI. Bukan rata-rata metrik per fold.
    """
    cv = TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP)
    ys, preds, prevs = [], [], []

    for i, (tr, va) in enumerate(cv.split(X_train), 1):
        model = buat_model(nama, params, n_jobs=1).fit(X_train.iloc[tr], y_train.iloc[tr])
        preds.append(model.predict(X_train.iloc[va]))
        ys.append(y_train.iloc[va].to_numpy())
        prevs.append(X_train.iloc[va]["Close"].to_numpy())
        if tampil_fold:
            print(f"    fold {i}: latih {len(tr):>4} baris | validasi {len(va)} baris "
                  f"({tanggal_train.iloc[va].min().date()} s.d. {tanggal_train.iloc[va].max().date()})")

    y_all, p_all, prev_all = np.concatenate(ys), np.concatenate(preds), np.concatenate(prevs)
    if tampil_fold:
        print(f"    total baris tervalidasi (digabung): {len(y_all)} dari {len(X_train)} baris training")
    return evaluate_all(y_all, p_all, prev_all)


def jalankan(path_data, n_iter, tuning):
    X_train, X_test, y_train, y_test, d_train, d_test = siapkan_data(path_data)
    print(f"Data       : {path_data}")
    print(f"Training   : {len(X_train)} baris ({d_train.min().date()} s.d. {d_train.max().date()})")
    print(f"Testing    : {len(X_test)} baris ({d_test.min().date()} s.d. {d_test.max().date()})")
    print(f"Tuning     : {'RandomizedSearchCV, ' + str(n_iter) + ' iterasi x ' + str(N_SPLITS) + ' fold' if tuning else 'tidak (parameter default)'}\n")

    hasil = []
    for nama in MODELS:
        print(f"=== {nama} ===")
        if tuning:
            params, skor = cari_parameter(nama, X_train, y_train, n_iter)
            print(f"  Parameter terbaik : {params}")
            print(f"  Skor pemilihan (MAE rata-rata per fold): {skor:.4f}")
        else:
            params = dict(DEFAULT_PARAMS[nama])

        # b. Validasi (CV): metrik dari prediksi out-of-fold yang digabung
        print("  Validasi (CV):")
        m_cv = proses_validasi_cv(nama, params, X_train, y_train, d_train, tampil_fold=True)

        # a. Training: dilatih di seluruh 80% data, diuji di data yang sama
        model = buat_model(nama, params).fit(X_train, y_train)
        m_train = evaluate_all(y_train, model.predict(X_train), X_train["Close"])

        # c. Testing: model yang sama, diuji di 20% data terbaru
        m_test = evaluate_all(y_test, model.predict(X_test), X_test["Close"])

        for proses, m in (("Training", m_train), ("Validasi (CV)", m_cv), ("Testing", m_test)):
            hasil.append({"Model": nama, "Proses": proses, **m})
        print()

    return pd.DataFrame(hasil)


def tampilkan(df):
    kolom = {"MAE": 2, "RMSE": 2, "MAPE": 4, "Akurasi": 3, "Akurasi_Toleransi": 1, "Akurasi_Arah": 1}
    judul = {"MAE": "MAE", "RMSE": "RMSE", "MAPE": "MAPE%", "Akurasi": "Akurasi%",
             "Akurasi_Toleransi": "+-0,5%", "Akurasi_Arah": "Arah%"}
    lebar = 94
    print("=" * lebar)
    print(f"{'Model':<10}{'Proses':<15}" + "".join(f"{judul[k]:>10}" for k in kolom))
    print("-" * lebar)
    for nama, g in df.groupby("Model", sort=False):
        for _, r in g.iterrows():
            nilai = "".join(f"{'-':>10}" if pd.isna(r[k]) else f"{r[k]:>10.{d}f}" for k, d in kolom.items())
            print(f"{r['Model']:<10}{r['Proses']:<15}{nilai}")
        print("-" * lebar)
    print("Catatan: Training = in-sample; Validasi (CV) = out-of-fold di dalam training "
          "(dipakai memilih parameter);\n         Testing = satu-satunya evaluasi akhir.")


def main():
    parser = argparse.ArgumentParser(description="Metrik & akurasi: Training, Validasi (CV), Testing")
    parser.add_argument("--data", help="lokasi usdidr_clean.csv (otomatis dicari kalau tidak diisi)")
    parser.add_argument("--n-iter", type=int, default=N_ITER, help=f"iterasi tuning (default {N_ITER})")
    parser.add_argument("--no-tune", action="store_true", help="lewati tuning, pakai parameter default")
    parser.add_argument("--out", default="hasil_evaluasi.csv", help="lokasi CSV hasil")
    args = parser.parse_args()

    df = jalankan(cari_data(args.data), args.n_iter, tuning=not args.no_tune)
    tampilkan(df)
    df.to_csv(args.out, index=False)
    print(f"\nHasil disimpan ke {args.out}")


if __name__ == "__main__":
    main()
