"""Project audit: submission format, stability, outliers, unseen cities, December sanity."""
import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error
from train_predict import add_features, fit, predict

train = add_features(pd.read_csv("data/train_test.csv")).sort_values("date").reset_index(drop=True)
valid = add_features(pd.read_csv("data/validation.csv"))
sub = pd.read_csv("validation_predictions.csv")
tmpl = pd.read_csv("data/validation_predictions_template.csv")
early, ho = train[train["date"] <= "2025-08-31"], train[train["date"] > "2025-08-31"]

print("1) SUBMISSION FILE")
print("columns:", list(sub.columns), "| rows:", len(sub))
print("same ids and order as template:", sub["load_id"].equals(tmpl["load_id"]))
m = valid.merge(sub, on="load_id")
print("rate min/mean/max:", sub["predicted_rate"].agg(["min", "mean", "max"]).round(1).tolist())
print("rpm min/median/max:", (m["predicted_rate"] / m["distance"]).agg(["min", "median", "max"]).round(2).tolist())

print("\n2) STABILITY (train on all earlier months, test one month)")
for mth in range(4, 11):
    a, b = train[train["date"].dt.month < mth], train[train["date"].dt.month == mth]
    print(f"month {mth}: MAE ${mean_absolute_error(b['posted_rate'], predict(fit(a), b)):,.2f} ({len(b)} loads)")

print("\n3) OUTLIERS (Sep-Oct holdout)")
err = predict(fit(early), ho) - ho["posted_rate"].to_numpy()
r = (ho["posted_rate"] / ho["distance"]).to_numpy()
ext = (r < 1) | (r > 5)
print(f"rpm outside $1-5: {ext.sum()} loads ({ext.mean()*100:.2f}%)")
print(f"MAE normal ${np.abs(err[~ext]).mean():,.2f} | MAE extreme ${np.abs(err[ext]).mean():,.2f}")
top = np.argsort(-np.abs(err))[:50]
print(f"50 worst loads = {np.sum(err[top]**2) / np.sum(err**2) * 100:.1f}% of squared error")
print(f"RMSE all ${np.sqrt(np.mean(err**2)):,.2f} | RMSE without extreme ${np.sqrt(np.mean(err[~ext]**2)):,.2f}")

print("\n4) UNSEEN CITIES (hide 6 cities from training)")
rng = np.random.default_rng(0)
cities = rng.choice(sorted(set(train["pickup"]) | set(train["delivery"])), 6, replace=False)
touch = lambda d: d["pickup"].isin(cities) | d["delivery"].isin(cities)
test = ho[touch(ho)]
seen = mean_absolute_error(test["posted_rate"], predict(fit(early), test))
hidden = mean_absolute_error(test["posted_rate"], predict(fit(early[~touch(early)]), test))
print(f"{len(test)} test loads | MAE cities seen ${seen:,.2f} | cities hidden ${hidden:,.2f}")

print("\n5) DECEMBER ROUTE vs HISTORY")
h = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne") & (train["equipment"] == "Dry Van")]
print(len(h), "historical loads | distance min/median/max:", h["distance"].agg(["min", "median", "max"]).tolist())
print(f"median rate ${h['posted_rate'].median():,.2f} | median rpm ${(h['posted_rate'] / h['distance']).median():.3f}")
dec = pd.read_csv("data/december_chart_inputs.csv")
print("December predictions min/max:", dec["predicted_rate"].min(), dec["predicted_rate"].max())