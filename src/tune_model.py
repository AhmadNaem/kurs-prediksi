import json
import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from config import DATA_DIR, MODELS_DIR, N_LAGS

N_ITER, N_SPLITS, GAP, RANDOM_STATE = 20, 5, 1, 42

XGB_PARAM_DIST = {
    "n_estimators": [200, 500, 800], "max_depth": [3, 4, 5],
    "learning_rate": [0.01, 0.05, 0.1], "reg_lambda": [0.5, 1.0, 2.0],
}
LGBM_PARAM_DIST = {
    "n_estimators": [200, 500, 800], "num_leaves": [7, 15, 31],
    "max_depth": [-1, 4, 6], "learning_rate": [0.01, 0.05, 0.1],
}

def _make_cv(): return TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP)

def _search(estimator, param_dist, X, y):
    search = RandomizedSearchCV(estimator, param_dist, n_iter=N_ITER, scoring="neg_mean_absolute_error", 
                                cv=_make_cv(), random_state=RANDOM_STATE, n_jobs=-1, refit=False)
    search.fit(X, y)
    return search.best_params_, -search.best_score_

def main():
    train = pd.read_csv(DATA_DIR / "data_training.csv")
    fitur = ["Open", "High", "Low", "Close"] + [f"Lag{i}" for i in range(1, N_LAGS + 1)]
    X_train, y_train = train[fitur], train["Target"]
    
    xgb_factory = lambda **p: XGBRegressor(random_state=RANDOM_STATE, n_jobs=1, **p)
    lgbm_factory = lambda **p: LGBMRegressor(random_state=RANDOM_STATE, n_jobs=1, verbose=-1, subsample_freq=1, **p)

    print(f"=== Tuning XGBoost ===")
    xgb_p, xgb_mae = _search(xgb_factory(), XGB_PARAM_DIST, X_train, y_train)
    print(f"=== Tuning LightGBM ===")
    lgbm_p, lgbm_mae = _search(lgbm_factory(), LGBM_PARAM_DIST, X_train, y_train)
    
    result = {
        "XGBoost": {"params": xgb_p, "cv_mae": round(xgb_mae, 4)},
        "LightGBM": {"params": lgbm_p, "cv_mae": round(lgbm_mae, 4)}
    }
    with open(MODELS_DIR / "best_params.json", "w") as f:
        json.dump(result, f, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print("Parameter terbaik disimpan.")

if __name__ == "__main__":
    main()