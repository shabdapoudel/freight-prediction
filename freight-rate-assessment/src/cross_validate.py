import sys, json
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pipeline import clean_core, CAT_COLS, FEATURES

df = pd.read_csv("data/train_test.csv")
df = clean_core(df)
for c in CAT_COLS:
    df[c] = df[c].astype("category")
df = df.sort_values("date").reset_index(drop=True)

configs = {
    "baseline (lr=0.05, depth=6, iter=400)": dict(max_iter=400, learning_rate=0.05, max_depth=6, l2_regularization=0.1),
    "shallower (lr=0.05, depth=4, iter=400)": dict(max_iter=400, learning_rate=0.05, max_depth=4, l2_regularization=0.1),
    "lower-lr (lr=0.02, depth=6, iter=800)": dict(max_iter=800, learning_rate=0.02, max_depth=6, l2_regularization=0.1),
    "more-reg (lr=0.05, depth=6, l2=1.0)": dict(max_iter=400, learning_rate=0.05, max_depth=6, l2_regularization=1.0),
}

tscv = TimeSeriesSplit(n_splits=5)
dates = df["date"].values
X, y = df[FEATURES], df["posted_rate"]

print("=== 5-fold expanding-window TimeSeriesSplit CV ===")
results = {}
for name, params in configs.items():
    maes, mapes = [], []
    for tr_idx, te_idx in tscv.split(df):
        m = HistGradientBoostingRegressor(categorical_features=CAT_COLS, random_state=42, **params)
        m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        pred = m.predict(X.iloc[te_idx])
        maes.append(mean_absolute_error(y.iloc[te_idx], pred))
        mapes.append(float(np.mean(np.abs((y.iloc[te_idx]-pred)/y.iloc[te_idx]))*100))
    results[name] = {"mae_mean": np.mean(maes), "mae_std": np.std(maes), "mape_mean": np.mean(mapes), "folds_mae": maes}
    print(f"{name:42s} MAE {np.mean(maes):7.2f} ± {np.std(maes):5.2f}   MAPE {np.mean(mapes):5.2f}%   folds={[round(x,1) for x in maes]}")

with open("outputs/cv_results.json","w") as f:
    json.dump(results, f, indent=2, default=float)
