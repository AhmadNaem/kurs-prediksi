import json
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import MinMaxScaler
from config import DATA_DIR, MODELS_DIR, N_LAGS
from evaluate import evaluate_all

DEFAULT_XGB = dict(n_estimators=500, max_depth=4, learning_rate=0.05, random_state=42)
DEFAULT_LGBM = dict(n_estimators=500, num_leaves=15, learning_rate=0.05, random_state=42, verbose=-1, subsample_freq=1)

def load_best_params():
    path = MODELS_DIR / "best_params.json"
    xgb_p, lgbm_p = dict(DEFAULT_XGB), dict(DEFAULT_LGBM)
    if path.exists():
        with open(path) as f: best = json.load(f)
        xgb_p.update(best.get("XGBoost", {}).get("params", {}))
        lgbm_p.update(best.get("LightGBM", {}).get("params", {}))
    return xgb_p, lgbm_p

def train_final():
    train = pd.read_csv(DATA_DIR / "data_training.csv")
    test = pd.read_csv(DATA_DIR / "data_testing.csv")
    fitur = ["Open", "High", "Low", "Close"] + [f"Lag{i}" for i in range(1, N_LAGS + 1)]
    
    X_train, y_train = train[fitur], train["Target"]
    X_test = test[fitur]
    
    scaler_y = joblib.load(MODELS_DIR / "scaler_y.pkl")
    
    y_train_rupiah = train["Target_Aktual"]
    y_test_rupiah = test["Target_Aktual"]
    close_train_rupiah = train["Close_Aktual"]
    close_test_rupiah = test["Close_Aktual"]
    
    xgb_p, lgbm_p = load_best_params()
    models = {"XGBoost": XGBRegressor(**xgb_p), "LightGBM": LGBMRegressor(**lgbm_p)}
    
    metrics, pred_test_rupiah = {}, {}
    for nama, model in models.items():
        model.fit(X_train, y_train)
        
        pred_train_sc = model.predict(X_train)
        pred_train_rupiah = scaler_y.inverse_transform(pred_train_sc.reshape(-1, 1)).flatten()
        
        pred_scaled = model.predict(X_test)
        pred_rupiah = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
        pred_test_rupiah[nama] = pred_rupiah
        
        metrics[nama] = {
            "Training": evaluate_all(y_train_rupiah, pred_train_rupiah, close_train_rupiah),
            "Testing": evaluate_all(y_test_rupiah, pred_rupiah, close_test_rupiah),
        }
        
    joblib.dump(models["XGBoost"], MODELS_DIR / "xgboost_model.pkl")
    joblib.dump(models["LightGBM"], MODELS_DIR / "lightgbm_model.pkl")

    # --- WEB 100% DATA ---
    df_raw = pd.read_csv(DATA_DIR / "data_raw_full.csv").sort_values("Tanggal")
    scaler_x_full = MinMaxScaler()
    scaler_y_full = MinMaxScaler()
    X_all_scaled = scaler_x_full.fit_transform(df_raw[fitur])
    y_all_scaled = scaler_y_full.fit_transform(df_raw[["Target"]])
    
    joblib.dump(scaler_x_full, MODELS_DIR / "scaler_full.pkl")
    joblib.dump(scaler_y_full, MODELS_DIR / "scaler_y_full.pkl")

    web_models = {"XGBoost": XGBRegressor(**xgb_p), "LightGBM": LGBMRegressor(**lgbm_p)}
    for model in web_models.values(): model.fit(X_all_scaled, y_all_scaled.ravel())
    joblib.dump(web_models["XGBoost"], MODELS_DIR / "xgboost_model_full.pkl")
    joblib.dump(web_models["LightGBM"], MODELS_DIR / "lightgbm_model_full.pkl")

    result = {
        "metrics": metrics, "features": fitur, "n_lags": N_LAGS,
        "history": {
            "tanggal": test["Tanggal"].tolist(), "aktual": y_test_rupiah.tolist(),
            "prediksi_xgboost": pred_test_rupiah["XGBoost"].tolist(), "prediksi_lightgbm": pred_test_rupiah["LightGBM"].tolist()
        }
    }
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(result, f, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print("Training final selesai.")

if __name__ == "__main__":
    train_final()