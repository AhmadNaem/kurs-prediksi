"""
app.py
Aplikasi web Flask: prediksi Close besok kurs USD/IDR (XGBoost & LightGBM) dan
halaman perbandingan model.

Jalankan:   python app.py          (dari folder mana pun)
Mode debug: FLASK_DEBUG=1 python app.py
"""

import json
import math
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# Rentang kurs yang dianggap masuk akal. Samakan dengan MIN_KURS/MAX_KURS di
# src/preprocessing.py kalau suatu saat dilebarkan.
MIN_KURS, MAX_KURS = 6000, 22000

# (nama field form, label untuk pesan error)
FIELDS = [
    ("open", "Open"),
    ("high", "High"),
    ("low", "Low"),
    ("close", "Close"),
    ("lag1", "Close kemarin (Lag1)"),
    ("lag2", "Close 2 hari lalu (Lag2)"),
    ("lag3", "Close 3 hari lalu (Lag3)"),
]

# Kolom opsional "Close besok (aktual)". TIDAK termasuk FIELDS dan tidak pernah
# masuk ke fitur model -- hanya dipakai untuk membandingkan hasil prediksi.
TARGET_LABEL = "Close besok (aktual)"

app = Flask(__name__)


# --------------------------------------------------------------------------- #
# Memuat model & hasil evaluasi
# --------------------------------------------------------------------------- #
def _load_artifacts():
    """Mengembalikan (artifacts, pesan_error). Salah satunya selalu None."""
    wajib = ["xgboost_model.pkl", "lightgbm_model.pkl", "metrics.json"]
    hilang = [n for n in wajib if not (MODELS_DIR / n).exists()]
    if hilang:
        return None, (
            f"File berikut belum ada di folder models: {', '.join(hilang)}. "
            "Jalankan 'python src/tune_model.py' (opsional), lalu "
            "'python src/train_model.py' untuk melatih model."
        )
    try:
        with open(MODELS_DIR / "metrics.json") as f:
            metrics = json.load(f)
        art = {
            "xgb": joblib.load(MODELS_DIR / "xgboost_model.pkl"),
            "lgbm": joblib.load(MODELS_DIR / "lightgbm_model.pkl"),
            "metrics": metrics,
        }
        return art, None
    except Exception as exc:  # versi library berbeda, file rusak, dsb.
        return None, (
            f"Model gagal dimuat ({type(exc).__name__}: {exc}). "
            "Latih ulang dengan 'python src/train_model.py' memakai versi library "
            "yang sama dengan requirements.txt."
        )


ARTIFACTS, MODEL_ERROR = _load_artifacts()


@app.template_filter("fmt")
def fmt(value, desimal=2):
    """Format angka gaya Indonesia: 16709.5 -> 16.709,50"""
    if value is None:
        return "-"
    s = f"{value:,.{desimal}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


# --------------------------------------------------------------------------- #
# Validasi input
# --------------------------------------------------------------------------- #
def _parse_angka(teks: str):
    teks = teks.strip()
    if "," in teks:                       # "16.709,50" -> "16709.50"
        teks = teks.replace(".", "").replace(",", ".")
    return float(teks)


def _parse_form(form):
    """Mengembalikan (nilai_mentah, angka, daftar_error)."""
    mentah = {k: (form.get(k) or "").strip() for k, _ in FIELDS}
    angka, errors = {}, []

    for kunci, label in FIELDS:
        if mentah[kunci] == "":
            errors.append(f"{label} belum diisi.")
            continue
        try:
            v = _parse_angka(mentah[kunci])
        except ValueError:
            errors.append(f"{label} bukan angka yang valid.")
            continue
        if not math.isfinite(v):
            errors.append(f"{label} bukan angka yang valid.")
        elif not (MIN_KURS <= v <= MAX_KURS):
            errors.append(f"{label} di luar rentang wajar kurs USD/IDR ({MIN_KURS:,} sampai {MAX_KURS:,}).".replace(",", "."))
        else:
            angka[kunci] = v

    if "high" in angka and "low" in angka and angka["high"] < angka["low"]:
        errors.append("High harus lebih besar atau sama dengan Low.")

    # Target pembanding (opsional): boleh kosong, tapi kalau diisi harus valid.
    mentah["target"] = (form.get("target") or "").strip()
    if mentah["target"] != "":
        try:
            v = _parse_angka(mentah["target"])
        except ValueError:
            errors.append(f"{TARGET_LABEL} bukan angka yang valid.")
        else:
            if not math.isfinite(v):
                errors.append(f"{TARGET_LABEL} bukan angka yang valid.")
            elif not (MIN_KURS <= v <= MAX_KURS):
                errors.append(f"{TARGET_LABEL} di luar rentang wajar kurs USD/IDR ({MIN_KURS:,} sampai {MAX_KURS:,}).".replace(",", "."))
            else:
                angka["target"] = v

    return mentah, angka, errors


def _render_input(errors=None, values=None, status=200):
    return render_template(
        "input_data.html",
        active="input",
        errors=errors or [],
        values=values or {},
        model_error=MODEL_ERROR,
        min_kurs=MIN_KURS,
        max_kurs=MAX_KURS,
    ), status


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.route("/", methods=["GET"])
def input_data():
    return _render_input()


@app.route("/prediksi", methods=["POST"])
def prediksi():
    if ARTIFACTS is None:
        return _render_input(errors=[MODEL_ERROR], values=request.form, status=503)

    mentah, angka, errors = _parse_form(request.form)
    if errors:
        return _render_input(errors=errors, values=mentah, status=400)

    # Urutan fitur diambil dari metrics.json supaya selalu sama dengan saat training.
    fitur = ARTIFACTS["metrics"]["features"]                 # ["Open", ..., "Lag3"]
    X = pd.DataFrame([[angka[f.lower()] for f in fitur]], columns=fitur)

    pred_xgb = float(ARTIFACTS["xgb"].predict(X)[0])
    pred_lgbm = float(ARTIFACTS["lgbm"].predict(X)[0])
    close = angka["close"]

    def ringkas(pred):
        selisih = pred - close
        return {
            "nilai": round(pred, 2),
            "selisih": round(selisih, 2),
            "persen": round(selisih / close * 100, 3),
            "arah": "naik" if selisih > 0 else ("turun" if selisih < 0 else "tetap"),
        }

    # Perbandingan dengan target (hanya kalau diisi). Dihitung SETELAH prediksi,
    # jadi nilai target tidak memengaruhi hasil model sama sekali.
    target = angka.get("target")
    banding = None
    if target is not None:
        def arah(a, b):
            return (a > b) - (a < b)          # +1 naik, -1 turun, 0 tetap

        banding = []
        for nama, pred in (("XGBoost", pred_xgb), ("LightGBM", pred_lgbm)):
            selisih = pred - target
            banding.append({
                "model": nama,
                "prediksi": pred,
                "selisih": selisih,
                "persen": abs(selisih) / target * 100,
                "arah_benar": arah(pred, close) == arah(target, close),
            })

    # Grafik pergerakan: 3 hari lalu -> hari ini (aktual), lalu ke prediksi besok.
    grafik = {
        "labels": ["3 hari lalu", "2 hari lalu", "Kemarin", "Hari ini",
                   "Besok" if target is not None else "Besok (prediksi)"],
        "aktual": [angka["lag3"], angka["lag2"], angka["lag1"], close, target],
        "xgboost": [None, None, None, close, round(pred_xgb, 2)],
        "lightgbm": [None, None, None, close, round(pred_lgbm, 2)],
    }

    return render_template(
        "prediksi.html",
        active="input",
        close_hari_ini=close,
        xgb=ringkas(pred_xgb),
        lgbm=ringkas(pred_lgbm),
        banding=banding,
        target=target,
        grafik=grafik,
    )


def _ringkas_metrik(metrics: dict, data_split: dict):
    """Menyiapkan kartu ringkasan (data testing) dan baris tabel per proses."""
    model_list = ("XGBoost", "LightGBM")
    uji = {n: metrics[n]["Testing"] for n in model_list}

    kartu = []
    for kunci, label in (("MAE", "MAE"), ("MAPE", "MAPE (%)"), ("RMSE", "RMSE")):
        kartu.append({
            "label": f"{label} (data testing)",
            "terbaik": min(model_list, key=lambda n: uji[n][kunci]),
            "nilai": {n: uji[n][kunci] for n in model_list},
        })

    terbaik_mae = min(model_list, key=lambda n: uji[n]["MAE"])
    n_train = (data_split or {}).get("training", {}).get("jumlah")
    n_test = (data_split or {}).get("testing", {}).get("jumlah")
    proses = (
        ("Training", "Training", f"Data training ({n_train} hari)" if n_train else "Data training"),
        ("Tuning_CV", "Validasi (CV)", "Validasi TimeSeriesSplit di dalam data training, dipakai memilih parameter"),
        ("Testing", "Testing", f"Data testing ({n_test} hari)" if n_test else "Data testing"),
    )

    baris = []
    for nama in model_list:
        tersedia = [(k, lbl, ket) for k, lbl, ket in proses if metrics[nama].get(k)]
        for i, (kunci, label, ket) in enumerate(tersedia):
            baris.append({
                "model": nama,
                "proses": label,
                "m": metrics[nama][kunci],
                "keterangan": ket,
                "awal": i == 0,
                "span": len(tersedia),
                "terbaik": kunci == "Testing" and nama == terbaik_mae,
            })
    return kartu, baris


@app.route("/perbandingan", methods=["GET"])
def perbandingan():
    if ARTIFACTS is None:
        return render_template("perbandingan.html", active="perbandingan", model_error=MODEL_ERROR), 503

    data = ARTIFACTS["metrics"]
    kartu, baris = _ringkas_metrik(data["metrics"], data.get("data_split"))

    return render_template(
        "perbandingan.html",
        active="perbandingan",
        model_error=None,
        kartu=kartu,
        baris=baris,
        history=data["history"],
        data_split=data.get("data_split"),
        base_rate=data.get("base_rate_naik"),
    )


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
