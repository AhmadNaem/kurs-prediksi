import pandas as pd
from config import CLEAN_DATA_PATH, TEST_SIZE, N_LAGS

TARGET_COLUMN = "Target"

def build_lag_features(df: pd.DataFrame, n_lags: int = N_LAGS) -> pd.DataFrame:
    df = df.copy()
    if "Tanggal" in df.columns:
        df = df.sort_values("Tanggal").reset_index(drop=True)
        
    for k in range(1, n_lags + 1):
        df[f"Lag{k}"] = df["Close"].shift(k)
        
    df[TARGET_COLUMN] = df["Close"].shift(-1)
    
    lag_cols = [f"Lag{k}" for k in range(1, n_lags + 1)]
    df = df.dropna(subset=lag_cols + [TARGET_COLUMN])
    return df.reset_index(drop=True)

def split_train_test(df: pd.DataFrame, n_lags: int = N_LAGS, test_size: float = TEST_SIZE):
    idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:idx]
    test_df = df.iloc[idx:]
    
    fitur = ["Open", "High", "Low", "Close"] + [f"Lag{k}" for k in range(1, n_lags + 1)]
    
    X_train, y_train = train_df[fitur], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[fitur], test_df[TARGET_COLUMN]
    
    return X_train, X_test, y_train, y_test, train_df["Tanggal"], test_df["Tanggal"]