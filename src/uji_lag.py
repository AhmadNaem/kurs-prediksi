import pandas as pd
import numpy as np
import json
import joblib
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from config import DATA_DIR, MODELS_DIR

def evaluasi_lag(n_lags):
    train = pd.read_csv(DATA_DIR / "data_training.csv")
    test = pd.read_csv(DATA_DIR / "data_testing.csv")
    scaler_y = joblib.load(MODELS_DIR / "scaler_y.pkl")
    
    fitur = ["Open", "High", "Low", "Close"] + [f"Lag{i}" for i in range(1, n_lags + 1)]
    
    X_train, y_train = train[fitur], train["Target"] # Target = Delta
    X_test = test[fitur]
    
    # Ambil Harga Mutlak asli dan Harga Close untuk konversi
    y_test_rupiah = test["Target_Aktual"]
    close_test = test["Close_Aktual"]
    
    model = XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    
    pred_scaled = model.predict(X_test)
    
    # 1. Kembalikan skala (inverse transform) ke Delta Rupiah
    pred_delta = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    
    # 2. Ubah Delta menjadi Harga Mutlak (Harga hari ini + Delta)
    pred_mutlak = close_test + pred_delta
    
    # 3. Hitung error menggunakan Harga Mutlak
    mae = mean_absolute_error(y_test_rupiah, pred_mutlak)
    rmse = np.sqrt(mean_squared_error(y_test_rupiah, pred_mutlak))
    mape = np.mean(np.abs((y_test_rupiah - pred_mutlak) / y_test_rupiah)) * 100
    return mae, rmse, mape

if __name__ == "__main__":
    print("=== EKSPERIMEN JUMLAH LAG (3 - 7) ===")
    print(f"{'Lag':<5} | {'MAE (Rp)':<10} | {'RMSE':<10} | {'MAPE (%)':<10}")
    print("-" * 50)
    
    hasil = []
    for n in range(3, 8):
        mae, rmse, mape = evaluasi_lag(n)
        print(f"{n:<5} | {mae:<10.2f} | {rmse:<10.2f} | {mape:<10.4f}")
        hasil.append((n, mae))
        
    terbaik = min(hasil, key=lambda x: x[1])
    print(f"\nKesimpulan: Jumlah Lag terbaik adalah {terbaik[0]} (MAE terkecil: {terbaik[1]:.2f} Rupiah)")
    
    MODELS_DIR.mkdir(exist_ok=True)
    with open(MODELS_DIR / "best_lag.json", "w") as f:
        json.dump({"n_lags": terbaik[0]}, f)
    print(f"Konfigurasi Lag ({terbaik[0]}) disimpan.")