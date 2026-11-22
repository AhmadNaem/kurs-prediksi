import numpy as np
from config import TOLERANSI_PCT

def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))

def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true != 0
    if not np.any(mask): return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

def accuracy_mape(y_true, y_pred) -> float:
    return 100.0 - mape(y_true, y_pred)

def within_tolerance(y_true, y_pred, tol_pct: float = TOLERANSI_PCT) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true != 0
    if not np.any(mask): return 0.0
    err_pct = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]) * 100
    return float(np.mean(err_pct <= tol_pct) * 100)

def directional_accuracy(y_true, y_pred, y_prev):
    y_true, y_pred, y_prev = (np.asarray(a) for a in (y_true, y_pred, y_prev))
    mask = y_true != y_prev
    if mask.sum() == 0:
        return None
    benar = np.sign(y_pred[mask] - y_prev[mask]) == np.sign(y_true[mask] - y_prev[mask])
    return float(np.mean(benar) * 100)

def evaluate_all(y_true, y_pred, y_prev=None) -> dict:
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