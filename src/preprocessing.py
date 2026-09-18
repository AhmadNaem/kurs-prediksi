"""
preprocessing.py
Tahap Pre-Processing Data — sesuai Proposal BAB III.E.1

Langkah:
1. Pengecekan missing value
2. Penyesuaian format tanggal
3. Pengurutan data berdasarkan waktu
4. Pemilihan variabel (Tanggal, Open, High, Low, Close)
"""

import pandas as pd


REQUIRED_COLUMNS = ["Tanggal", "Open", "High", "Low", "Close"]


def load_raw_data(path: str) -> pd.DataFrame:
    """Membaca dataset mentah kurs USD/IDR (CSV/XLSX) dari Yahoo Finance."""
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Menjalankan 4 tahap preprocessing sesuai proposal."""
    df = df.copy()

    # 1. Pengecekan missing value -> hapus baris kosong pada kolom inti
    missing_check_cols = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
    df = df.dropna(subset=missing_check_cols)

    # 2. Penyesuaian format tanggal
    if "Tanggal" not in df.columns and "Date" in df.columns:
        df = df.rename(columns={"Date": "Tanggal"})
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
    df = df.dropna(subset=["Tanggal"])

    # 3. Pengurutan data berdasarkan waktu
    df = df.sort_values("Tanggal").reset_index(drop=True)

    # 4. Pemilihan variabel
    df = df[REQUIRED_COLUMNS]

    return df


if __name__ == "__main__":
    raw = load_raw_data("../data/usdidr_historis.csv")
    clean = preprocess(raw)
    clean.to_csv("../data/usdidr_clean.csv", index=False)
    print(f"Data bersih: {len(clean)} baris")
