import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from config import CLEAN_DATA_PATH, DATA_DIR, MODELS_DIR

def proses():
    print("1. Membaca data bersih...")
    df = pd.read_csv(CLEAN_DATA_PATH, parse_dates=["Tanggal"]).sort_values("Tanggal")
    
    if df["Close"].mean() < 100:
        raise ValueError("ERROR: File usdidr_clean.csv berisi angka desimal (0-1). Pastikan data Rupiah asli!")

    print("2. Mengecek fitur Lag dan Target Delta...")
    for i in range(1, 8):
        if f"Lag{i}" not in df.columns:
            df[f"Lag{i}"] = df["Close"].shift(i)
            
    # TARGET DIUBAH MENJADI SELISIH (DELTA)
    if "Target" not in df.columns:
        df["Target"] = df["Close"].shift(-1) - df["Close"]
        
    df = df.dropna(subset=[f"Lag{i}" for i in range(1, 8)] + ["Target"]).reset_index(drop=True)
    df.to_csv(DATA_DIR / "data_raw_full.csv", index=False)
    
    print("3. Split 80% Training dan 20% Testing...")
    idx = int(len(df) * 0.8)
    train = df.iloc[:idx].copy()
    test = df.iloc[idx:].copy()
    
    print("4. Normalisasi Fitur (X) dan Target Delta (Y)...")
    fitur = ["Open", "High", "Low", "Close"] + [f"Lag{i}" for i in range(1, 8)]
    
    # Simpan nilai mutlak asli (untuk evaluasi di Rupiah)
    train["Target_Aktual"] = train["Close"] + train["Target"] 
    train["Close_Aktual"] = train["Close"]
    test["Target_Aktual"] = test["Close"] + test["Target"]
    test["Close_Aktual"] = test["Close"]
    
    scaler_x = MinMaxScaler()
    train[fitur] = scaler_x.fit_transform(train[fitur])
    test[fitur] = scaler_x.transform(test[fitur])
    
    scaler_y = MinMaxScaler()
    train["Target"] = scaler_y.fit_transform(train[["Target"]])
    test["Target"] = scaler_y.transform(test[["Target"]])
    
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(scaler_x, MODELS_DIR / "scaler.pkl")
    joblib.dump(scaler_y, MODELS_DIR / "scaler_y.pkl")
    
    print("5. Menyimpan data...")
    train.to_csv(DATA_DIR / "data_training.csv", index=False)
    test.to_csv(DATA_DIR / "data_testing.csv", index=False)
    print("Selesai!")

if __name__ == "__main__":
    proses()