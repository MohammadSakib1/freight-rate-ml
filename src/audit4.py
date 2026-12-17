import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error
from train_predict import add_features, fit, matrix

train = add_features(pd.read_csv("data/train_test.csv")).sort_values("date")
early, ho = train[train["date"] <= "2025-08-31"], train[train["date"] > "2025-08-31"]
model = fit(early)
dist, y, X = ho["distance"].to_numpy(), ho["posted_rate"].to_numpy(), matrix(ho)
base = mean_absolute_error(y, model.predict(X) * dist)
print(f"base MAE {base:.2f}\n\nPermutation importance (MAE increase when shuffled):")

rng, res = np.random.default_rng(0), {}
for c in X.columns:
    inc = []
    for _ in range(3):
        Xp = X.copy()
        Xp[c] = rng.permutation(Xp[c].to_numpy())
        inc.append(mean_absolute_error(y, model.predict(Xp) * dist) - base)
    res[c] = np.mean(inc)
print(pd.Series(res).sort_values(ascending=False).round(2).to_string())

ho = ho.assign(err=np.abs(model.predict(X) * dist - y), rpm=y / dist)
ho = ho[(ho["rpm"] >= 1) & (ho["rpm"] <= 5)]
print("\nMAE (normal loads) by distance band:")
print(ho.groupby(pd.cut(ho["distance"], [0, 250, 500, 1000, 2000, 4000]), observed=True)["err"].agg(["mean", "count"]).round(2))
print("\nMAE (normal loads) by equipment:")
print(ho.groupby("equipment")["err"].mean().round(2))