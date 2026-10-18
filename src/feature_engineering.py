"""
feature_engineering.py
Pembentukan lag feature dan pembagian data training/testing
(Proposal BAB III.C tahap 4-5, BAB III.E.2).
"""

import pandas as pd

from config import CLEAN_DATA_PATH, DATA_DIR, TEST_SIZE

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


def split_index(n_rows: int, test_size: float = TEST_SIZE) -> int:
    """Indeks awal data testing (batas training/testing)."""
    return int(n_rows * (1 - test_size))


def split_train_test(df: pd.DataFrame, test_size: float = TEST_SIZE):
    """Pembagian kronologis: data lama = training, data terbaru = testing."""
    idx = split_index(len(df), test_size)
    train_df = df.iloc[:idx]
    test_df = df.iloc[idx:]

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    return X_train, X_test, y_train, y_test, train_df["Tanggal"], test_df["Tanggal"]


if __name__ == "__main__":
    clean = pd.read_csv(CLEAN_DATA_PATH, parse_dates=["Tanggal"])
    featured = build_lag_features(clean)
    out = DATA_DIR / "usdidr_features.csv"
    featured.to_csv(out, index=False)
    print(f"Data dengan lag feature: {len(featured)} baris -> {out}")
