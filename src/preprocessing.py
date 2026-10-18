"""
preprocessing.py
Tahap Pre-Processing Data.

Langkah sesuai Proposal BAB III.E.1:
1. Pengecekan missing value
2. Penyesuaian format tanggal
3. Pengurutan data berdasarkan waktu
4. Pemilihan variabel (Tanggal, Open, High, Low, Close)

Langkah TAMBAHAN (tidak ada di proposal -- perlu dijelaskan di Bab III/metodologi),
dibuat karena dataset Yahoo Finance mengandung angka rusak:
5. Perbaikan angka yang rusak/tidak masuk akal
6. Deteksi & interpolasi nilai placeholder yang berulang

Konsistensi OHLC (High >= Low, Close/Open di antara Low-High) TIDAK diperbaiki
otomatis; hanya dilaporkan lewat laporan_konsistensi_ohlc(), karena data FX
Yahoo memang sering tidak konsisten antar kolom dan menghapusnya akan mengubah data.

Catatan: interpolasi (langkah 6) dan rolling median center=True memakai nilai
tetangga di sisi masa depan. Efeknya terbatas pada baris yang diperbaiki, tapi
sebaiknya disebut sebagai keterbatasan.

CATATAN PENTING SOAL MIN_KURS/MAX_KURS:
Rentang ini dipakai untuk menentukan apakah sebuah angka "masuk akal"
sebagai kurs USD/IDR. Kalau di masa depan kurs asli bergerak jauh di luar
rentang ini, rentang ini WAJIB dilebarkan dulu secara manual sebelum
menjalankan ulang script ini pada data yang baru.
"""

import pandas as pd
import numpy as np

from config import RAW_DATA_PATH, CLEAN_DATA_PATH

REQUIRED_COLUMNS = ["Tanggal", "Open", "High", "Low", "Close"]
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]

# --- SESUAIKAN INI kalau update data ke tahun-tahun berikutnya ---
MIN_KURS, MAX_KURS = 6000, 22000


def load_raw_data(path: str, sep=None) -> pd.DataFrame:
    """Membaca dataset mentah kurs USD/IDR (CSV/XLSX) dari Yahoo Finance.
    Parameter `sep` opsional: kalau None, dicoba deteksi otomatis (';' atau ',')."""
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)

    if sep is None:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            first_line = f.readline()
        sep = ";" if first_line.count(";") > first_line.count(",") else ","

    return pd.read_csv(path, sep=sep)


def _reconstruct_corrupted_number(raw_value, reference):
    """Memperbaiki angka yang rusak dengan mencoba semua kemungkinan posisi
    titik desimal dari sisa digit yang ada, lalu memilih kandidat yang
    (a) berada dalam rentang wajar kurs (MIN_KURS-MAX_KURS), dan
    (b) paling dekat dengan nilai referensi. Kalau tidak ada kandidat yang
    masuk rentang, fallback ke kandidat manapun yang paling dekat referensi.
    """
    digits = raw_value.replace(".", "").replace(",", "")
    best_val, best_diff = None, None
    best_fallback, best_fallback_diff = None, None

    for split in range(1, len(digits) + 1):
        intpart, decpart = digits[:split], digits[split:]
        if intpart == "" or (len(intpart) > 1 and intpart[0] == "0"):
            continue
        try:
            val = float(f"{intpart}.{decpart}") if decpart else float(intpart)
        except ValueError:
            continue

        diff = abs(val - reference) if reference is not None else 0

        if best_fallback is None or diff < best_fallback_diff:
            best_fallback, best_fallback_diff = val, diff

        if MIN_KURS <= val <= MAX_KURS:
            if best_val is None or diff < best_diff:
                best_val, best_diff = val, diff

    return best_val if best_val is not None else best_fallback


def _fix_corrupted_numbers(df: pd.DataFrame) -> pd.DataFrame:
    """Memperbaiki nilai yang rusak formatnya ATAU tidak masuk akal
    besarannya (di luar MIN_KURS-MAX_KURS), dengan referensi dinamis dari
    nilai bersih lain di baris yang sama, atau Close hari sebelumnya."""
    df = df.copy()
    fixed = {c: [] for c in PRICE_COLUMNS}
    prev_close = None

    for _, row in df.iterrows():
        raw, clean_vals = {}, []
        for c in PRICE_COLUMNS:
            s = str(row[c])
            v = None
            if s.count(".") <= 1:
                try:
                    v = float(s)
                except ValueError:
                    v = None
            if v is not None and MIN_KURS <= v <= MAX_KURS:
                raw[c] = v
                clean_vals.append(v)
            else:
                raw[c] = ("SUSPECT", s)

        ref = (sum(clean_vals) / len(clean_vals)) if clean_vals else prev_close

        for c in PRICE_COLUMNS:
            v = raw[c]
            if isinstance(v, tuple):
                v = _reconstruct_corrupted_number(v[1], ref)
            fixed[c].append(v)

        if fixed["Close"][-1] is not None:
            prev_close = fixed["Close"][-1]

    for c in PRICE_COLUMNS:
        df[c] = fixed[c]

    row_median = df[PRICE_COLUMNS].median(axis=1)
    for c in PRICE_COLUMNS:
        valid = row_median > 0
        deviates = (df[c] - row_median).abs() / row_median > 0.30
        df.loc[valid & deviates, c] = np.nan

    return df


def _fix_placeholder_duplicates(df: pd.DataFrame, max_iter: int = 5) -> pd.DataFrame:
    """Mendeteksi nilai yang berulang identik (>=2 kali) DAN menyimpang
    >2% dari median 11 hari di sekitarnya -> dianggap placeholder,
    dihapus lalu diinterpolasi berbasis waktu. Diulang sampai konvergen."""
    df = df.set_index("Tanggal")

    for _ in range(max_iter):
        changed = 0
        for c in PRICE_COLUMNS:
            counts = df[c].value_counts()
            repeated_vals = counts[counts >= 2].index
            rolling_med = df[c].rolling(11, center=True, min_periods=3).median()
            is_placeholder = df[c].isin(repeated_vals) & (
                (df[c] - rolling_med).abs() / rolling_med > 0.02
            )
            changed += is_placeholder.sum()
            df.loc[is_placeholder, c] = np.nan
            df[c] = df[c].interpolate(method="time")
        if changed == 0:
            break

    # Jaring pengaman: NaN yang masih tersisa (mis. di ujung data)
    for c in PRICE_COLUMNS:
        df[c] = df[c].ffill().bfill()

    return df.reset_index()


def preprocess(df: pd.DataFrame, fix_corruption: bool = True) -> pd.DataFrame:
    """Menjalankan seluruh tahap preprocessing."""
    df = df.copy()

    if "Tanggal" not in df.columns and "Date" in df.columns:
        df = df.rename(columns={"Date": "Tanggal"})

    # dayfirst=True salah kalau dipaksakan ke format ISO (yyyy-mm-dd) --
    # jadi dicoba dulu dua-duanya, pilih yang menghasilkan NaT paling sedikit.
    parsed_iso = pd.to_datetime(df["Tanggal"], errors="coerce", dayfirst=False)
    parsed_dmy = pd.to_datetime(df["Tanggal"], errors="coerce", dayfirst=True)
    df["Tanggal"] = parsed_iso if parsed_iso.isna().sum() <= parsed_dmy.isna().sum() else parsed_dmy
    df = df.dropna(subset=["Tanggal"])
    df = df.sort_values("Tanggal").reset_index(drop=True)

    if fix_corruption:
        df = _fix_corrupted_numbers(df)
        df = _fix_placeholder_duplicates(df)

    missing_check_cols = [c for c in PRICE_COLUMNS if c in df.columns]
    df = df.dropna(subset=missing_check_cols)
    df = df.sort_values("Tanggal").reset_index(drop=True)
    df = df[REQUIRED_COLUMNS]

    return df


def laporan_konsistensi_ohlc(df: pd.DataFrame) -> dict:
    """Menghitung baris yang kolom OHLC-nya tidak konsisten (hanya laporan,
    data TIDAK diubah)."""
    return {
        "High < Low": int((df["High"] < df["Low"]).sum()),
        "Close > High": int((df["Close"] > df["High"]).sum()),
        "Close < Low": int((df["Close"] < df["Low"]).sum()),
        "Open > High": int((df["Open"] > df["High"]).sum()),
        "Open < Low": int((df["Open"] < df["Low"]).sum()),
        "Open == Close": int((df["Open"] == df["Close"]).sum()),
    }


if __name__ == "__main__":
    raw = load_raw_data(str(RAW_DATA_PATH))
    clean = preprocess(raw)
    clean.to_csv(CLEAN_DATA_PATH, index=False)
    print(f"Data bersih: {len(clean)} baris -> {CLEAN_DATA_PATH}")
    print(clean.describe())
    print("\nLaporan konsistensi OHLC (tidak diperbaiki otomatis):")
    for k, v in laporan_konsistensi_ohlc(clean).items():
        print(f"  {k}: {v} baris")
