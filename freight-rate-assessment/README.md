# Freight Rate Prediction — Machine Learning Engineer Assessment

Predicts freight `posted_rate` from load attributes (route, equipment, weight,
distance, and two market signals), validated with a time-based holdout, then
used to fill in `validation_predictions.csv` and the fixed December 2025
chart inputs.

See `Freight_Rate_Assessment_Report.docx` (submitted separately, also
regenerable — see below) for the full write-up: data-quality issues found,
validation approach, model reasoning, and the December chart.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python src/cross_validate.py   # optional: reproduces the 5-fold CV / hyperparameter comparison
python src/pipeline.py
```

`cross_validate.py` isn't required for the final predictions — it's the
model-selection step, kept separate and runnable on its own so the choice of
`max_depth=4` isn't just asserted in the report. It writes
`outputs/cv_results.json`, which `pipeline.py` picks up if present.

`pipeline.py` reads `data/train_test.csv`, `data/validation.csv`,
`data/validation_predictions_template.csv` and
`data/december_chart_inputs.csv`, and writes to `outputs/`:

- `validation_predictions.csv` — final `load_id,predicted_rate` submission file
- `december_chart_inputs.csv` — the provided file with `predicted_rate` filled in
- `model.joblib` — the fitted scikit-learn model
- `metrics.json` — holdout metrics, CV results, permutation feature
  importance, residual diagnostics by equipment/distance band, the
  lane-level bias significance test, the December extrapolation check, and
  the forecasted December market_index/quote_signal values

Then run the provided scorer to validate the output files and regenerate the
chart:

```bash
python src/score.py --predictions outputs/validation_predictions.csv \
  --december-predictions outputs/december_chart_inputs.csv \
  --output-dir outputs/scorer_results
```

## Approach, in brief

- **Split**: time-based (earliest ~80% of calendar days for training, most
  recent ~20% held out) rather than random, since the final task extrapolates
  to December — a period the labeled data never covers. A single split is
  cheap but can get a lucky/unlucky holdout window, so it's backed by a
  5-fold expanding-window time-series CV (`cross_validate.py`) used to pick
  between 4 hyperparameter configurations honestly. The single-split MAE
  this model reports ($127) is from the config CV showed generalizes best
  (`max_depth=4`), not the first thing tried.
- **Cleaning**: sign-flipped weight values (abs'd), missing weight (median
  imputed), and missing `market_index` (imputed per-date, since it's a daily
  market-wide signal rather than a per-row one).
- **Model**: `HistGradientBoostingRegressor` on distance, weight, equipment,
  pickup/delivery city, `market_index`, `quote_signal`, and date parts
  (day-of-week, month, day-of-year, weekend flag).
- **Residual diagnostics**: the model under-predicts as distance grows
  (worst beyond 2,000 miles) and under-predicts Reefer more than Dry
  Van/Flatbed — a real, quantified weak spot, not just an average MAE
  number. The December lane (Dry Van, 360 mi) happens to sit in the
  best-behaved distance band.
- **December gap**: `market_index`/`quote_signal` aren't present in
  `december_chart_inputs.csv`. Two small linear models (day-of-week
  sin/cos + day-of-year trend) forecast both signals forward from the
  labeled daily averages, then checked against the training range before
  trusting them (both land inside the observed range), and fed into the
  same rate model alongside the fixed lane features.

Full reasoning, metrics, data-quality notes, the lane-bias significance
test, and the resulting chart are in the report.
