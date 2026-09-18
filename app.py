"""
app.py
Website Prediksi Kurs USD/IDR — implementasi dari:
  - Gambar 6 (Usecase)      : input kurs, lihat prediksi, lihat perbandingan model
  - Gambar 7 (Activity)     : input -> proses fitur -> prediksi -> tampilkan hasil/grafik
  - Gambar 8-10 (Wireframe) : halaman Input Data, Prediksi, Perbandingan Model
"""

import json
import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

MODELS_DIR = "models"
xgb_model = joblib.load(f"{MODELS_DIR}/xgboost_model.pkl")
lgbm_model = joblib.load(f"{MODELS_DIR}/lightgbm_model.pkl")

with open(f"{MODELS_DIR}/metrics.json") as f:
    METRICS = json.load(f)

FEATURE_ORDER = ["Open", "High", "Low", "Close", "Lag1", "Lag2", "Lag3"]


@app.route("/", methods=["GET"])
def input_data():
    """Halaman Input Data (Gambar 8)."""
    return render_template("input_data.html")


@app.route("/prediksi", methods=["POST"])
def prediksi():
    """Halaman Hasil Prediksi (Gambar 9) - use case 'Lihat hasil prediksi'."""
    form = request.form
    fitur = {
        "Open": float(form["open"]),
        "High": float(form["high"]),
        "Low": float(form["low"]),
        "Close": float(form["close"]),
        "Lag1": float(form["lag1"]),
        "Lag2": float(form["lag2"]),
        "Lag3": float(form["lag3"]),
    }
    X = np.array([[fitur[c] for c in FEATURE_ORDER]])

    pred_xgb = float(xgb_model.predict(X)[0])
    pred_lgbm = float(lgbm_model.predict(X)[0])

    return render_template(
        "prediksi.html",
        close_hari_ini=fitur["Close"],
        pred_xgb=round(pred_xgb, 2),
        pred_lgbm=round(pred_lgbm, 2),
    )


@app.route("/perbandingan", methods=["GET"])
def perbandingan():
    """Halaman Perbandingan Model (Gambar 10) - metrik MAE, RMSE, MAPE."""
    return render_template(
        "perbandingan.html",
        metrics=METRICS["metrics"],
        history=METRICS["history"],
    )


if __name__ == "__main__":
    app.run(debug=True)
