import json
import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from config import DATA_DIR, MODELS_DIR, N_LAGS

N_ITER, N_SPLITS, GAP, RANDOM_STATE = 20, 5, 1, 42

XGB_PARAM_DIST = {
    "n_estimators": [500, 800, 1000], "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.05, 0.1], "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9], "reg_alpha": [0, 0.1, 0.5],
    "reg_lambda": [1.0, 1.5, 2.0], "min_child_weight": [1, 3, 5]
}
LGBM_PARAM_DIST = {
    "n_estimators": [500, 800, 1000], "num_leaves": [15, 31, 50],
    "max_depth": [4, 5, 6, -1], "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.7, 0.8, 0.9], "colsample_bytree": [0.7, 0.8, 0.9],
    "reg_alpha": [0, 0.1, 0.5], "reg_lambda": [1.0, 1.5, 2.0],
    "min_data_in_leaf": [10, 20, 50]
}

def _make_cv(): return TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP)

def _search(estimator, param_dist, X, y):
    # Fokus menekan RMSE
    search = RandomizedSearchCV(estimator, param_dist, n_iter=N_ITER, 
                                scoring="neg_root_mean_squared_error", 
                                cv=_make_cv(), random_state=RANDOM_STATE, n_jobs=-1, refit=False)
    search.fit(X, y)
    return search.best_params_, -search.best_score_

def main():
    train = pd.read_csv(DATA_DIR / "data_training.csv")
    fitur = ["Open", "High", "Low", "Close"] + [f"Lag{i}" for i in range(1, N_LAGS + 1)]
    X_train, y_train = train[fitur], train["Target"]
    
    xgb_factory = lambda **p: XGBRegressor(random_state=RANDOM_STATE, n_jobs=1, **p)
    lgbm_factory = lambda **p: LGBMRegressor(random_state=RANDOM_STATE, n_jobs=1, verbose=-1, subsample_freq=1, **p)

    print("=== Tuning XGBoost (Fokus RMSE) ===")
    xgb_p, xgb_rmse = _search(xgb_factory(), XGB_PARAM_DIST, X_train, y_train)
    print("=== Tuning LightGBM (Fokus RMSE) ===")
    lgbm_p, lgbm_rmse = _search(lgbm_factory(), LGBM_PARAM_DIST, X_train, y_train)
    
    result = {
        "XGBoost": {"params": xgb_p, "cv_mae": round(xgb_rmse, 4)}, 
        "LightGBM": {"params": lgbm_p, "cv_mae": round(lgbm_rmse, 4)}
    }
    with open(MODELS_DIR / "best_params.json", "w") as f:
        json.dump(result, f, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print("Parameter terbaik disimpan.")

if __name__ == "__main__":
    main()