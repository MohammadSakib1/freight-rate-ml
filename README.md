# Freight Rate Prediction

Predicts `posted_rate` for freight loads (Spotter ML take-home).

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Put `train_test.csv`, `validation.csv`, `validation_predictions_template.csv` and `december_chart_inputs.csv` in `data/`.

## Run

```
python src/train_predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Outputs: `validation_predictions.csv`, completed `data/december_chart_inputs.csv`, `scorer_results/candidate_december.png`.

## Approach

- Split: chronological. Learn Jan-Aug, test Sep-Oct (MAE ~$98.75, baseline ~$1,179). Final model uses all 48,000 labeled loads.
- Cleaning: negative weights (sign errors) made positive; missing weight imputed by the model's own handling of NaN.
- Features: distance, weight, coordinates, straight-line distance, lat/lon differences, day of week, equipment.
- Dropped: `market_index` and `quote_signal` (absent from the December input), `month` and `day_of_year` (training has no Nov/Dec).
- Model: HistGradientBoosting with absolute loss, predicting rate per mile, then multiplied by distance.
- Notebooks `01_eda`, `02_preprocessing`, `03_experiments` hold the exploration and experiments.
