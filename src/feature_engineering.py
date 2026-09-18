"""
feature_engineering.py
Pembuatan Lag Feature — sesuai Proposal BAB III.E.2 dan persamaan (9)

Fitur yang dibentuk (7 fitur input, sesuai Gambar 8 wireframe):
    Open_t, High_t, Low_t, Close_t, Lag1 (Close_t-1), Lag2 (Close_t-2), Lag3 (Close_t-3)
Target:
    Close_t+1
"""

import pandas as pd

FEATURE_COLUMNS = ["Open", "High", "Low", "Close", "Lag1", "Lag2", "Lag3"]
TARGET_COLUMN = "Target"


def build_lag_features(df: pd.DataFrame, n_lags: int = 3) -> pd.DataFrame:
    """Membentuk lag feature dari kolom Close dan target Close_t+1."""
    df = df.copy()

    for k in range(1, n_lags + 1):
        df[f"Lag{k}"] = df["Close"].shift(k)

    # Target: nilai Close pada periode berikutnya (Close_t+1)
    df[TARGET_COLUMN] = df["Close"].shift(-1)

    # Buang baris yang lag-nya belum lengkap (n_lags baris pertama)
    # dan baris terakhir yang belum punya target
    df = df.dropna(subset=[f"Lag{k}" for k in range(1, n_lags + 1)] + [TARGET_COLUMN])

    return df.reset_index(drop=True)


def split_train_test(df: pd.DataFrame, test_size: float = 0.2):
    """Pembagian dataset berdasarkan urutan waktu (bukan acak)."""
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    return X_train, X_test, y_train, y_test, train_df["Tanggal"], test_df["Tanggal"]


if __name__ == "__main__":
    clean = pd.read_csv("../data/usdidr_clean.csv", parse_dates=["Tanggal"])
    featured = build_lag_features(clean)
    featured.to_csv("../data/usdidr_features.csv", index=False)
    print(f"Data dengan lag feature: {len(featured)} baris")
