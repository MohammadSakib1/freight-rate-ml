"""Train on labeled loads, predict validation loads and the fixed December route."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
import joblib

DATA = Path("data")
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
NUM = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance",
       "weight", "lat_diff", "lon_diff", "geo_dist", "dow"]


def add_features(d):
    d = d.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["weight"] = d["weight"].abs()  # negative weights are sign errors
    d["dow"] = d["date"].dt.dayofweek
    d["lat_diff"] = d["delivery_lat"] - d["pickup_lat"]
    d["lon_diff"] = d["delivery_lon"] - d["pickup_lon"]
    la1, lo1, la2, lo2 = (np.radians(d[c]) for c in
                          ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"])
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    d["geo_dist"] = 2 * 3958.76 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return d


def matrix(d):
    eq = pd.DataFrame({e: (d["equipment"] == e).astype(float) for e in EQUIPMENT}, index=d.index)
    return pd.concat([d[NUM], eq], axis=1)


def fit(d):
    model = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05,
                                          max_iter=400, random_state=42)
    model.fit(matrix(d), d["posted_rate"] / d["distance"])  # target = rate per mile
    return model


def predict(model, d):
    return np.maximum(model.predict(matrix(d)) * d["distance"].to_numpy(), 1.0)


def main():
    train = add_features(pd.read_csv(DATA / "train_test.csv")).sort_values("date")
    valid = add_features(pd.read_csv(DATA / "validation.csv"))

    # 1) chronological check: learn Jan-Aug, test Sep-Oct
    early, holdout = train[train["date"] <= "2025-08-31"], train[train["date"] > "2025-08-31"]
    mae = mean_absolute_error(holdout["posted_rate"], predict(fit(early), holdout))
    print(f"Holdout (Sep-Oct) MAE: ${mae:,.2f}")

    # 2) final model on all 48,000 labeled loads
    model = fit(train)
    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump(model, "artifacts/model.joblib")

    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    pred = pd.Series(predict(model, valid), index=valid["load_id"])
    template["predicted_rate"] = template["load_id"].map(pred)
    assert template["predicted_rate"].notna().all() and len(template) == 12_000
    template[["load_id", "predicted_rate"]].to_csv("validation_predictions.csv", index=False)
    print("Wrote validation_predictions.csv")

    # 3) fixed December route (coordinates come from the training data)
    coords = pd.concat([
        train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).drop_duplicates("city").set_index("city")
    coords.to_json("artifacts/cities.json", orient="index")

    dec = pd.read_csv(DATA / "december_chart_inputs.csv")
    d = dec.copy()
    d["pickup_lat"], d["pickup_lon"] = (d["pickup"].map(coords["lat"]), d["pickup"].map(coords["lon"]))
    d["delivery_lat"], d["delivery_lon"] = (d["delivery"].map(coords["lat"]), d["delivery"].map(coords["lon"]))
    dec["predicted_rate"] = predict(model, add_features(d)).round(2)
    dec.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print("Filled data/december_chart_inputs.csv")
    print(dec[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()