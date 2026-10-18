"""
evaluate.py
Metrik evaluasi — MAE, RMSE, MAPE (Proposal BAB II.B.7-9, persamaan 10-12),
ditambah metrik akurasi (permintaan dosen).

Definisi "akurasi" pada regresi tidak baku, jadi ada tiga ukuran:
- Akurasi (100 - MAPE)  : ukuran paling umum; 100% berarti prediksi sempurna.
- Akurasi toleransi     : % prediksi yang meleset <= TOLERANSI_PCT dari nilai aktual.
- Akurasi arah          : % prediksi arah naik/turun (dibanding Close hari ini) yang benar.
"""

import numpy as np

from config import TOLERANSI_PCT


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def accuracy_mape(y_true, y_pred) -> float:
    """Akurasi = 100% - MAPE."""
    return 100.0 - mape(y_true, y_pred)


def within_tolerance(y_true, y_pred, tol_pct: float = TOLERANSI_PCT) -> float:
    """Persentase prediksi yang selisihnya <= tol_pct% dari nilai aktual."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    err_pct = np.abs((y_true - y_pred) / y_true) * 100
    return float(np.mean(err_pct <= tol_pct) * 100)


def directional_accuracy(y_true, y_pred, y_prev):
    """Persentase arah (naik/turun) yang ditebak benar.

    Arah dihitung relatif terhadap Close hari ini (y_prev). Hari ketika kurs
    aktual tidak berubah (flat) diabaikan. Mengembalikan None kalau tidak ada
    hari yang bisa dinilai.
    """
    y_true, y_pred, y_prev = (np.asarray(a) for a in (y_true, y_pred, y_prev))
    mask = y_true != y_prev
    if mask.sum() == 0:
        return None
    benar = np.sign(y_pred[mask] - y_prev[mask]) == np.sign(y_true[mask] - y_prev[mask])
    return float(np.mean(benar) * 100)


def evaluate_all(y_true, y_pred, y_prev=None) -> dict:
    """Seluruh metrik dalam satu dict.

    y_prev (Close hari ini) diperlukan untuk akurasi arah; tanpa itu nilainya None.
    """
    hasil = {
        "MAE": round(mae(y_true, y_pred), 4),
        "RMSE": round(rmse(y_true, y_pred), 4),
        "MAPE": round(mape(y_true, y_pred), 4),
        "Akurasi": round(accuracy_mape(y_true, y_pred), 4),
        "Akurasi_Toleransi": round(within_tolerance(y_true, y_pred), 2),
        "Akurasi_Arah": None,
    }
    if y_prev is not None:
        arah = directional_accuracy(y_true, y_pred, y_prev)
        hasil["Akurasi_Arah"] = None if arah is None else round(arah, 2)
    return hasil


def proporsi_hari_naik(y_true, y_prev) -> float:
    """Persentase hari ketika kurs naik (dari hari yang tidak flat).
    Jadi acuan membaca akurasi arah: menebak naik terus akan benar sebesar ini."""
    y_true, y_prev = np.asarray(y_true), np.asarray(y_prev)
    mask = y_true != y_prev
    return round(float(np.mean(y_true[mask] > y_prev[mask]) * 100), 2)
