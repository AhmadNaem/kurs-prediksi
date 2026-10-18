"""
walk_forward.py
Evaluasi tambahan: walk-forward per tahun pada periode testing.

Untuk tiap tahun di data testing, model dilatih ulang memakai SEMUA data sebelum
tahun itu, lalu diuji pada tahun tersebut. Hasilnya satu skor per tahun, sehingga
terlihat apakah satu model konsisten lebih baik atau hanya menang di satu periode.

Hyperparameter memakai hasil tune_model.py (dicari hanya di data training awal,
jadi tidak melihat data testing). Hasil utama penelitian tetap split 80/20 di
train_model.py; ini analisis pendukung.

Jalankan SETELAH train_model.py:
    python walk_forward.py
"""

import json

import numpy as np
import pandas as pd

from config import CLEAN_DATA_PATH, MODELS_DIR, TEST_SIZE
from feature_engineering import build_lag_features, split_index, FEATURE_COLUMNS, TARGET_COLUMN
from evaluate import evaluate_all, uji_dm_berpasangan
from train_model import load_best_params, build_models


def walk_forward(df: pd.DataFrame, xgb_params: dict, lgbm_params: dict, test_size: float = TEST_SIZE):
    start_test = split_index(len(df), test_size)
    test = df.iloc[start_test:]
    tahun_list = sorted(test["Tanggal"].dt.year.unique())

    per_tahun = []
    semua = {"y": [], "prev": [], "XGBoost": [], "LightGBM": [], "Naive": []}

    for tahun in tahun_list:
        idx_blok = test.index[test["Tanggal"].dt.year == tahun]
        awal = idx_blok.min()
        train = df.iloc[:awal]            # semua data sebelum blok ini (expanding window)
        blok = df.loc[idx_blok]

        xgb_model, lgbm_model = build_models(xgb_params, lgbm_params)
        xgb_model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
        lgbm_model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])

        y, prev = blok[TARGET_COLUMN].values, blok["Close"].values
        pred = {
            "XGBoost": xgb_model.predict(blok[FEATURE_COLUMNS]),
            "LightGBM": lgbm_model.predict(blok[FEATURE_COLUMNS]),
            "Naive": prev,
        }

        metrik = {
            "XGBoost": evaluate_all(y, pred["XGBoost"], prev),
            "LightGBM": evaluate_all(y, pred["LightGBM"], prev),
            "Naive": evaluate_all(y, pred["Naive"], None),
        }
        terbaik = min(("XGBoost", "LightGBM", "Naive"), key=lambda m: metrik[m]["MAE"])

        per_tahun.append({
            "tahun": int(tahun),
            "dari": str(blok["Tanggal"].min().date()),
            "sampai": str(blok["Tanggal"].max().date()),
            "n_train": int(len(train)),
            "n_test": int(len(blok)),
            "metrik": metrik,
            "terbaik_mae": terbaik,
        })

        semua["y"].append(y)
        semua["prev"].append(prev)
        for nama in ("XGBoost", "LightGBM", "Naive"):
            semua[nama].append(pred[nama])

        print(f"{tahun}: train={len(train)} test={len(blok)} | MAE XGB={metrik['XGBoost']['MAE']:.1f} "
              f"LGBM={metrik['LightGBM']['MAE']:.1f} Naive={metrik['Naive']['MAE']:.1f} -> terbaik {terbaik}")

    y_all = np.concatenate(semua["y"])
    prev_all = np.concatenate(semua["prev"])
    pred_all = {n: np.concatenate(semua[n]) for n in ("XGBoost", "LightGBM", "Naive")}

    gabungan = {
        "XGBoost": evaluate_all(y_all, pred_all["XGBoost"], prev_all),
        "LightGBM": evaluate_all(y_all, pred_all["LightGBM"], prev_all),
        "Naive": evaluate_all(y_all, pred_all["Naive"], None),
    }
    uji_dm = uji_dm_berpasangan(
        y_all, pred_all,
        [("XGBoost", "LightGBM"), ("XGBoost", "Naive"), ("LightGBM", "Naive")],
    )

    menang = {m: sum(1 for t in per_tahun if t["terbaik_mae"] == m) for m in ("XGBoost", "LightGBM", "Naive")}

    return {
        "per_tahun": per_tahun,
        "gabungan": gabungan,
        "uji_dm": uji_dm,
        "jumlah_tahun_terbaik": menang,
        "catatan": "Expanding window: tiap tahun uji dilatih ulang dengan seluruh data sebelumnya. "
                   "Hyperparameter tetap dari tune_model.py.",
    }


def main():
    df = build_lag_features(pd.read_csv(CLEAN_DATA_PATH, parse_dates=["Tanggal"]))
    xgb_params, lgbm_params, _ = load_best_params()

    hasil = walk_forward(df, xgb_params, lgbm_params)

    print("\nJumlah tahun dengan MAE terendah:", hasil["jumlah_tahun_terbaik"])
    print("Uji Diebold-Mariano (gabungan semua tahun):")
    for r in hasil["uji_dm"]:
        print(f"  {r['model_a']} vs {r['model_b']} [{r['loss']}]: p={r['p_value']:.4f} -> {r['kesimpulan']}")

    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / "walk_forward.json"
    with open(out, "w") as f:
        json.dump(hasil, f, indent=2)
    print(f"\nDisimpan ke {out}")


if __name__ == "__main__":
    main()
