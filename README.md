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

## Results (Sep-Oct holdout, trained on Jan-Aug)

| Model                                           | MAE ($) |
| ----------------------------------------------- | ------- |
| Mean baseline                                   | 1,179   |
| Random Forest                                   | 131     |
| Random Forest, rate per mile, no month features | 116     |
| HistGradientBoosting, absolute loss (final)     | 98.75   |

On the 98.6% of loads with a normal rate per mile, MAE is about $46. About 1.4% of loads have extreme, unpredictable rates and cause about 90% of the squared error. Full write-up: `report/report.docx`.

## Approach

- Split: chronological. Learn Jan-Aug, test Sep-Oct. The final model is retrained on all 48,000 labeled loads.
- Cleaning: negative weights (sign errors) made positive; missing weight is handled natively by the model.
- Features: distance, weight, coordinates, straight-line distance, lat/lon differences, day of week, equipment.
- Dropped: `market_index` and `quote_signal` (absent from the December input; adding `market_index` made Sep-Oct error worse), `month` and `day_of_year` (training has no Nov/Dec).
- Model: HistGradientBoosting with absolute loss, predicting rate per mile, then multiplied by distance.

## API (FastAPI)

After running `python src/train_predict.py` once (it saves the model to `artifacts/`), start the service:

```
uvicorn api:app --app-dir src --reload
```

Open `http://127.0.0.1:8000/docs` and call `POST /predict`:

```json
{
  "pickup": "Lexington",
  "delivery": "Fort Wayne",
  "distance": 360,
  "weight": 32000,
  "equipment": "Dry Van",
  "date": "2025-12-01"
}
```

Expected: `predicted_rate` about 821.57. Inputs are validated with Pydantic (distance and weight must be positive, equipment must be Dry Van, Flatbed or Reefer, unknown cities return an error).

## Repository guide

- `src/train_predict.py`: the final pipeline.
- `src/audit*.py`: checks behind the report (submission format, monthly stability, outliers, unseen cities, `market_index` test, feature importance).
- `notebooks/`: `01_eda`, `02_preprocessing` (earlier experiments, including a model that used `market_index`; it is not the submission) and `03_experiments` (model selection).

## Note on AI assistance

An AI assistant (Claude) was used for code review and drafting. All results were run and checked locally.
