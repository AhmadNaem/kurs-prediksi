from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent 
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

RAW_DATA_PATH = DATA_DIR / "usdidr_historis.csv"
CLEAN_DATA_PATH = DATA_DIR / "usdidr_clean.csv"

TEST_SIZE = 0.20      
TOLERANSI_PCT = 0.5   

# --- PENGATURAN LAG OTOMATIS ---
N_LAGS = 3
_best_lag_path = MODELS_DIR / "best_lag.json"

if _best_lag_path.exists():
    try:
        with open(_best_lag_path, "r") as f:
            N_LAGS = json.load(f).get("n_lags", 3)
    except Exception:
        pass