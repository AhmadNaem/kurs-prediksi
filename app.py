import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

import json
import math
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, flash, redirect, url_for
from werkzeug.utils import secure_filename
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from config import MODELS_DIR, N_LAGS
from train_model import train_final

app = Flask(__name__)
app.secret_key = "rahasia_skripsi_kurs"
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def _load_artifacts():
    wajib = ["xgboost_model.pkl", "lightgbm_model.pkl", "metrics.json", "scaler.pkl", "scaler_y.pkl"]
    if any(not (MODELS_DIR / n).exists() for n in wajib):
        return None, "Model belum ada. Silakan lakukan Training di menu Web terlebih dahulu."
    try:
        with open(MODELS_DIR / "metrics.json") as f: metrics = json.load(f)
        art = {
            "xgb": joblib.load(MODELS_DIR / "xgboost_model.pkl"),
            "lgbm": joblib.load(MODELS_DIR / "lightgbm_model.pkl"),
            "scaler_x": joblib.load(MODELS_DIR / "scaler.pkl"),
            "scaler_y": joblib.load(MODELS_DIR / "scaler_y.pkl"),
            "metrics": metrics,
        }
        return art, None
    except Exception as e:
        return None, f"Gagal memuat model: {e}"

ARTIFACTS, MODEL_ERROR = _load_artifacts()

@app.template_filter("fmt")
def fmt(value, desimal=2):
    if value is None: return "-"
    return f"{value:,.{desimal}f}".replace(",", "X").replace(".", ",").replace("X", ".")

def prediksi_multistep(model, scaler_x, scaler_y, data, n_steps, n_lags):
    current_data = data.copy()
    hasil = []
    
    fitur_scaler = ["Open", "High", "Low", "Close"] + [f"Lag{i}" for i in range(1, 8)]
    fitur_model = ["Open", "High", "Low", "Close"] + [f"Lag{i}" for i in range(1, n_lags + 1)]
    
    for _ in range(n_steps):
        row_data = {f: 0.0 for f in fitur_scaler}
        for f in fitur_model:
            row_data[f] = current_data[f]
            
        X_new_full = pd.DataFrame([row_data])[fitur_scaler]
        X_scaled_full = scaler_x.transform(X_new_full)
        X_model = pd.DataFrame(X_scaled_full, columns=fitur_scaler)[fitur_model]
        
        pred_sc = model.predict(X_model)
        delta_rupiah = float(scaler_y.inverse_transform(pred_sc.reshape(-1, 1))[0][0])
        
        close_hari_ini = current_data["Close"]
        pred_rupiah = close_hari_ini + delta_rupiah
        hasil.append(pred_rupiah)
        
        for i in range(n_lags, 1, -1):
            current_data[f"Lag{i}"] = current_data[f"Lag{i-1}"]
        current_data["Lag1"] = current_data["Close"]
        
        current_data["Close"] = pred_rupiah
        current_data["Open"] = pred_rupiah
        current_data["High"] = pred_rupiah
        current_data["Low"] = pred_rupiah
        
    return hasil

@app.route("/", methods=["GET", "POST"])
def input_data():
    if ARTIFACTS is None:
        return render_template("input_data.html", active="input", fitur=["open","high","low","close"], n_lags=3, model_error=MODEL_ERROR), 503
    
    n_lags = ARTIFACTS["metrics"].get("n_lags", 3)
    fitur = ARTIFACTS["metrics"]["features"]
    
    if request.method == "POST":
        try:
            angka = {}
            for f in fitur:
                val = request.form.get(f.lower())
                if not val: raise ValueError(f"Input {f} tidak boleh kosong")
                angka[f] = float(val.replace(',', '.'))
            
            target_str = request.form.get("target")
            target = None
            if target_str and target_str.strip() != "":
                target = float(target_str.replace(',', '.'))
            
            n_steps = 5
            pred_xgb_list = prediksi_multistep(ARTIFACTS["xgb"], ARTIFACTS["scaler_x"], ARTIFACTS["scaler_y"], angka, n_steps, n_lags)
            pred_lgbm_list = prediksi_multistep(ARTIFACTS["lgbm"], ARTIFACTS["scaler_x"], ARTIFACTS["scaler_y"], angka, n_steps, n_lags)
            
            pred_xgb = pred_xgb_list[0]
            pred_lgbm = pred_lgbm_list[0]
            
            close = angka["Close"]
            def ringkas(pred):
                selisih = pred - close
                return {"nilai": round(pred, 2), "selisih": round(selisih, 2),
                        "persen": round(selisih / close * 100, 3),
                        "arah": "naik" if selisih > 0 else ("turun" if selisih < 0 else "tetap")}
            
            banding = None
            if target is not None:
                banding = []
                for nama, pred in (("XGBoost", pred_xgb), ("LightGBM", pred_lgbm)):
                    selisih = pred - target
                    persen = abs(selisih) / target * 100
                    banding.append({
                        "model": nama, "prediksi": pred, "selisih": selisih, "persen": persen
                    })

            labels = [f"Lag{i}" for i in range(n_lags, 0, -1)] + ["Hari ini"] + [f"H+{i}" for i in range(1, n_steps + 1)]
            aktual_grafik = [angka[f"Lag{i}"] for i in range(n_lags, 0, -1)] + [close]
            
            if target is not None: aktual_grafik.append(target)
            else: aktual_grafik.append(None)
            for _ in range(1, n_steps): aktual_grafik.append(None)

            grafik = {
                "labels": labels, "aktual": aktual_grafik,
                "xgboost": [None]*n_lags + [close] + pred_xgb_list,
                "lightgbm": [None]*n_lags + [close] + pred_lgbm_list,
            }
            
            return render_template("prediksi.html", active="input", close_hari_ini=close,
                                   xgb=ringkas(pred_xgb), lgbm=ringkas(pred_lgbm), 
                                   banding=banding, target=target, grafik=grafik,
                                   pred_xgb_list=pred_xgb_list, pred_lgbm_list=pred_lgbm_list)
        except Exception as e:
            flash(str(e), "error")
            return redirect(url_for('input_data'))
            
    return render_template("input_data.html", active="input", fitur=fitur, n_lags=n_lags, model_error=None)

@app.route("/training", methods=["GET", "POST"])
def training():
    if request.method == "POST":
        file = request.files.get('file')
        if not file or file.filename == '': return redirect(url_for('training'))
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        try:
            if filename.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(filepath)
                filepath = filepath + ".csv"
                df.to_csv(filepath, index=False)
            
            import shutil
            shutil.copy(filepath, os.path.join('data', 'usdidr_clean.csv'))
            
            from siapkan_data import proses
            proses()
            train_final()
            
            global ARTIFACTS, MODEL_ERROR
            ARTIFACTS, MODEL_ERROR = _load_artifacts()
            flash("Training berhasil!", "success")
        except Exception as e:
            flash(f"Gagal training: {str(e)}", "error")
        return redirect(url_for('training'))
    return render_template("training.html", active="training", metrics=ARTIFACTS["metrics"] if ARTIFACTS else None)

@app.route("/testing", methods=["GET", "POST"])
def testing():
    hasil = None
    if request.method == "POST":
        file = request.files.get('file')
        if not file or file.filename == '': return redirect(url_for('testing'))
        try:
            df = pd.read_csv(file) if file.filename.endswith('.csv') else pd.read_excel(file)
            if "Tanggal" in df.columns: df["Tanggal"] = pd.to_datetime(df["Tanggal"])
            
            n_lags = ARTIFACTS["metrics"].get("n_lags", 3)
            fitur = ARTIFACTS["metrics"]["features"]
            
            if not all(f"Lag{i}" in df.columns for i in range(1, n_lags + 1)):
                for i in range(1, n_lags + 1): df[f"Lag{i}"] = df["Close"].shift(i)
            if "Target" not in df.columns: df["Target"] = df["Close"].shift(-1)
                
            df = df.dropna().reset_index(drop=True)
            X_test = df[fitur]
            
            # === PERBAIKAN LOGIKA TESTING ===
            # Cek apakah ini file data_testing.csv dari siapkan_data.py (punya Target_Aktual)
            if "Target_Aktual" in df.columns:
                y_test = df["Target_Aktual"].values
                close_vals = df["Close_Aktual"].values # Ambil harga asli Rupiah
                X_test_scaled = X_test.values # Fitur sudah di-scale di file
            else:
                # Jika file CSV baru (mentah)
                y_test = df["Target"].values
                close_vals = df["Close"].values # Ambil harga asli Rupiah
                # Normalisasi fitur mentah
                if df["Close"].mean() < 100: 
                    # Kalau ternyata yang di-upload data 0-1 tapi gak ada Target_Aktual
                    X_test = pd.DataFrame(ARTIFACTS["scaler_x"].inverse_transform(X_test), columns=X_test.columns)
                    y_test = ARTIFACTS["scaler_y"].inverse_transform(y_test.reshape(-1, 1)).flatten()
                X_test_scaled = ARTIFACTS["scaler_x"].transform(X_test)
            
            pred_xgb_sc = ARTIFACTS["xgb"].predict(X_test_scaled)
            pred_lgbm_sc = ARTIFACTS["lgbm"].predict(X_test_scaled)
            
            # Prediksi Delta
            pred_xgb_delta = ARTIFACTS["scaler_y"].inverse_transform(pred_xgb_sc.reshape(-1, 1)).flatten()
            pred_lgbm_delta = ARTIFACTS["scaler_y"].inverse_transform(pred_lgbm_sc.reshape(-1, 1)).flatten()
            
            # Konversi Delta ke Harga Mutlak (Harga hari ini + Delta)
            pred_xgb = close_vals + pred_xgb_delta
            pred_lgbm = close_vals + pred_lgbm_delta
            
            def hitung_metrik(y, p):
                return {"MAE": mean_absolute_error(y, p), "RMSE": math.sqrt(mean_squared_error(y, p)), "MAPE": np.mean(np.abs((y - p) / y)) * 100}
                
            max_pts = min(len(y_test), 50)
            labels = df["Tanggal"].dt.strftime('%Y-%m-%d').tolist()[:max_pts] if "Tanggal" in df.columns else list(range(max_pts))
            
            history_test = {"labels": labels, "aktual": y_test.tolist()[:max_pts], "xgb": pred_xgb.tolist()[:max_pts], "lgbm": pred_lgbm.tolist()[:max_pts]}

            hasil = {"XGBoost": hitung_metrik(y_test, pred_xgb), "LightGBM": hitung_metrik(y_test, pred_lgbm), "history": history_test}
            flash("Testing berhasil!", "success")
        except Exception as e:
            flash(f"Gagal testing: {str(e)}", "error")
    return render_template("testing.html", active="testing", hasil=hasil)

if __name__ == "__main__":
    app.run(debug=True)