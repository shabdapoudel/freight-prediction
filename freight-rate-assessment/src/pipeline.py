"""
Freight rate prediction pipeline.

Steps:
Load + clean train_test.csv
Feature engineering (date parts, cleaned weight, imputed market signal)
Time-based train/holdout split (last ~20% of calendar days held out)
Train HistGradientBoostingRegressor, evaluate on holdout
Refit on full labeled data
Predict validation.csv -> validation_predictions.csv
Forecast market_index / quote_signal forward into December (date-only signals)
Predict december_chart_inputs.csv predicted_rate column
Save everything , metrics/log file for the report
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

RNG = 42
IN = "data"
OUT = "outputs"

CAT_COLS = ["pickup", "delivery", "equipment"]
NUM_COLS = ["distance", "weight", "market_index", "quote_signal",
            "dow", "month", "doy", "is_weekend"]
FEATURES = CAT_COLS + NUM_COLS


def add_date_parts(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["doy"] = df["date"].dt.dayofyear
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    return df


def clean_core(df, market_lookup=None):
    df = df.copy()
    # Data-quality fix #1: weight has a sign-entry error on ~0.6% of rows
    # (negative values have the exact same distribution as positive ones).
    df["weight"] = df["weight"].abs()
    # remaining true missing weight -> median impute
    df["weight"] = df["weight"].fillna(df["weight"].median())

    """ Data-quality fix #2: market_index is missing on ~69% of *dates*
     (not missing at random by row - it's a daily market-wide signal, so
     every row sharing a date shares (almost) the same value). Impute
     using the mean of other rows on the same date; if an entire date has
     no observed value, fall back to the provided lookup table. """

    df = add_date_parts(df)
    date_mean = df.groupby("date")["market_index"].transform("mean")
    df["market_index"] = df["market_index"].fillna(date_mean)
    if df["market_index"].isna().any():
        if market_lookup is not None:
            df["market_index"] = df["market_index"].fillna(
                df["date"].map(market_lookup)
            )
        df["market_index"] = df["market_index"].fillna(df["market_index"].mean())
    return df


def main():
    df = pd.read_csv(f"{IN}/train_test.csv")
    df = clean_core(df)

    city_lookup = (
        pd.concat([
            df[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
            df[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
        ])
        .drop_duplicates("city")
        .set_index("city")
    )

    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    dates = np.sort(df["date"].unique())
    cut = dates[int(len(dates) * 0.8)]
    train_mask = df["date"] < cut
    tr, ho = df[train_mask], df[~train_mask]

    # max_depth=4 chosen over deeper trees after 5-fold expanding-window
    # TimeSeriesSplit CV showed it beats max_depth=6 on every fold
    # (mean MAE 150.9 vs 165.8) - see rigor_check.py / cv_results.json.
    model = HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.05,
        max_depth=4,
        l2_regularization=0.1,
        categorical_features=CAT_COLS,
        random_state=RNG,
    )
    model.fit(tr[FEATURES], tr["posted_rate"])
    pred_ho = model.predict(ho[FEATURES])

    mae = mean_absolute_error(ho["posted_rate"], pred_ho)
    rmse = mean_squared_error(ho["posted_rate"], pred_ho) ** 0.5
    mape = float(np.mean(np.abs((ho["posted_rate"] - pred_ho) / ho["posted_rate"])) * 100)
    r2 = 1 - np.sum((ho["posted_rate"] - pred_ho) ** 2) / np.sum(
        (ho["posted_rate"] - ho["posted_rate"].mean()) ** 2
    )

    # rate-per-mile-by-equipment average from train
    tr_rpm = (tr["posted_rate"] / tr["distance"])
    rpm_by_equip = tr.assign(rpm=tr_rpm).groupby("equipment", observed=True)["rpm"].mean()
    rpm_by_equip.index = rpm_by_equip.index.astype(str)
    naive_pred = ho["distance"].values * ho["equipment"].astype(str).map(rpm_by_equip).values
    naive_mae = mean_absolute_error(ho["posted_rate"], naive_pred)

    metrics = {
        "holdout_start_date": str(cut),
        "n_train": int(len(tr)),
        "n_holdout": int(len(ho)),
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE_pct": round(mape, 2),
        "R2": round(r2, 4),
        "naive_rate_per_mile_baseline_MAE": round(naive_mae, 2),
    }
    print("HOLDOUT METRICS:", json.dumps(metrics, indent=2))

    # ---- refit on all labeled data for final predictions ----
    final_model = HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.05,
        max_depth=4,
        l2_regularization=0.1,
        categorical_features=CAT_COLS,
        random_state=RNG,
    )
    final_model.fit(df[FEATURES], df["posted_rate"])

    # feature importance via permutation (cheap proxy: built-in not available for HGB,
    # so use permutation_importance on the holdout model/holdout set)
    from sklearn.inspection import permutation_importance
    perm = permutation_importance(
        model, ho[FEATURES], ho["posted_rate"], n_repeats=5, random_state=RNG, n_jobs=2
    )
    importances = sorted(
        zip(FEATURES, perm.importances_mean), key=lambda x: -x[1]
    )
    print("\nPERMUTATION IMPORTANCE (holdout model):")
    for name, val in importances:
        print(f"  {name:15s} {val:.4f}")

    """ validation.csv predictions """

    val = pd.read_csv(f"{IN}/validation.csv")
    val = clean_core(val)
    for c in CAT_COLS:
        val[c] = val[c].astype("category").cat.set_categories(df[c].cat.categories)
    val["predicted_rate"] = final_model.predict(val[FEATURES])

    template = pd.read_csv(f"{IN}/validation_predictions_template.csv")
    out = template[["load_id"]].merge(
        val[["load_id", "predicted_rate"]], on="load_id", how="left"
    )
    assert out["predicted_rate"].isna().sum() == 0, "missing predictions!"
    out.to_csv(f"{OUT}/validation_predictions.csv", index=False)
    print(f"\nWrote {OUT}/validation_predictions.csv  rows={len(out)}")

    """forecast market_index / quote_signal forward to December """

    daily = df.groupby("date", as_index=False)[["market_index", "quote_signal"]].mean()
    daily["dow"] = daily["date"].dt.dayofweek
    daily["doy"] = daily["date"].dt.dayofyear
    daily["dow_sin"] = np.sin(2 * np.pi * daily["dow"] / 7)
    daily["dow_cos"] = np.cos(2 * np.pi * daily["dow"] / 7)

    from sklearn.linear_model import LinearRegression
    sig_feats = ["doy", "dow_sin", "dow_cos"]
    mi_model = LinearRegression().fit(daily[sig_feats], daily["market_index"])
    qs_model = LinearRegression().fit(daily[sig_feats], daily["quote_signal"])

    dec_dates = pd.date_range("2025-12-01", "2025-12-31", freq="D")
    dec_sig = pd.DataFrame({"date": dec_dates})
    dec_sig["doy"] = dec_sig["date"].dt.dayofyear
    dec_sig["dow"] = dec_sig["date"].dt.dayofweek
    dec_sig["dow_sin"] = np.sin(2 * np.pi * dec_sig["dow"] / 7)
    dec_sig["dow_cos"] = np.cos(2 * np.pi * dec_sig["dow"] / 7)
    dec_sig["market_index"] = mi_model.predict(dec_sig[sig_feats])
    dec_sig["quote_signal"] = qs_model.predict(dec_sig[sig_feats])
    market_lookup = dict(zip(dec_sig["date"], dec_sig["market_index"]))

    """december_chart_inputs.csv predictions"""

    dec = pd.read_csv(f"{IN}/december_chart_inputs.csv")
    dec["date"] = pd.to_datetime(dec["date"])
    dec = dec.merge(dec_sig[["date", "market_index", "quote_signal"]], on="date", how="left")
    dec["weight"] = dec["weight"].abs()
    dec["dow"] = dec["date"].dt.dayofweek
    dec["month"] = dec["date"].dt.month
    dec["doy"] = dec["date"].dt.dayofyear
    dec["is_weekend"] = (dec["dow"] >= 5).astype(int)
    for c in CAT_COLS:
        dec[c] = dec[c].astype("category").cat.set_categories(df[c].cat.categories)
    dec["predicted_rate"] = final_model.predict(dec[FEATURES])

    dec_out = pd.read_csv(f"{IN}/december_chart_inputs.csv")
    dec_out["predicted_rate"] = dec["predicted_rate"].values
    dec_out["date"] = dec_out["date"]  # keep original string format
    dec_out.to_csv(f"{OUT}/december_chart_inputs.csv", index=False)
    print(f"Wrote {OUT}/december_chart_inputs.csv")
    print("\nDecember predicted_rate preview:\n", dec_out[["date", "predicted_rate"]])

    from scipy import stats as sstats
    ho2 = ho.copy()
    ho2["pred"] = pred_ho
    ho2["resid"] = ho2["posted_rate"] - ho2["pred"]
    by_equip = (
        ho2.groupby("equipment", observed=True)["resid"]
        .agg(mean_bias="mean", mae=lambda s: s.abs().mean(), n="count")
        .round(2)
    )
    ho2["dist_band"] = pd.cut(ho2["distance"], bins=[0, 200, 500, 1000, 2000, 10000],
                               labels=["0-200", "200-500", "500-1000", "1000-2000", "2000+"])
    by_dist = (
        ho2.groupby("dist_band", observed=True)["resid"]
        .agg(mean_bias="mean", mae=lambda s: s.abs().mean(), n="count")
        .round(2)
    )

    lane = df[(df["pickup"] == "Lexington") & (df["delivery"] == "Fort Wayne")
              & (df["equipment"] == "Dry Van")].copy()
    lane["pred"] = model.predict(lane[FEATURES])
    lane["resid"] = lane["posted_rate"] - lane["pred"]
    n_lane = len(lane)
    mean_resid = lane["resid"].mean()
    se = lane["resid"].std(ddof=1) / np.sqrt(n_lane)
    tstat, pval = sstats.ttest_1samp(lane["resid"], 0)
    ci_lo, ci_hi = sstats.t.interval(0.95, df=n_lane - 1, loc=mean_resid, scale=se)
    lane_check = {
        "n": int(n_lane), "mean_residual": round(float(mean_resid), 1),
        "ci95_low": round(float(ci_lo), 1), "ci95_high": round(float(ci_hi), 1),
        "t_stat": round(float(tstat), 2), "p_value": round(float(pval), 4),
    }
    print("\nLANE BIAS CHECK (Lexington->Fort Wayne, Dry Van):", lane_check)

    extrapolation_check = {
        "train_market_index_range": [float(df["market_index"].min()), float(df["market_index"].max())],
        "dec_forecast_market_index_range": [float(dec_sig["market_index"].min()), float(dec_sig["market_index"].max())],
        "train_quote_signal_range": [float(df["quote_signal"].min()), float(df["quote_signal"].max())],
        "dec_forecast_quote_signal_range": [float(dec_sig["quote_signal"].min()), float(dec_sig["quote_signal"].max())],
        "days_beyond_last_training_date": int((pd.Timestamp("2025-12-31") - df["date"].max()).days),
    }

    cv_results = None
    try:
        with open(f"{OUT}/cv_results.json") as f:
            cv_results = json.load(f)
    except FileNotFoundError:
        pass

    with open(f"{OUT}/metrics.json", "w") as f:
        json.dump(
            {
                "holdout_metrics": metrics,
                "cross_validation_5fold": cv_results,
                "permutation_importance": importances,
                "residual_bias_by_equipment": by_equip.reset_index().to_dict("records"),
                "residual_bias_by_distance_band": by_dist.reset_index().astype(str).to_dict("records"),
                "lane_bias_check_lexington_fortwayne_dryvan": lane_check,
                "december_extrapolation_check": extrapolation_check,
                "december_market_index_forecast": dec_sig[["date", "market_index", "quote_signal"]]
                .assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"))
                .to_dict("records"),
            },
            f,
            indent=2,
            default=float,
        )

    import joblib
    joblib.dump(final_model, f"{OUT}/model.joblib")


if __name__ == "__main__":
    main()
