"""
config.py
Path & konstanta bersama. Dipakai oleh semua script di src/ supaya bisa
dijalankan dari folder mana pun (tidak bergantung pada working directory).
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

RAW_DATA_PATH = DATA_DIR / "usdidr_historis.csv"
CLEAN_DATA_PATH = DATA_DIR / "usdidr_clean.csv"

TEST_SIZE = 0.20      # 20% data terbaru dipakai sebagai data testing
TOLERANSI_PCT = 0.5   # batas toleransi (%) untuk metrik "akurasi dalam toleransi"
