import pandas as pd
from train_predict import add_features

tr = add_features(pd.read_csv("data/train_test.csv"))
tr["rpm"] = tr["posted_rate"] / tr["distance"]
tr["ext"] = (tr["rpm"] < 1) | (tr["rpm"] > 5)
tr["month"] = tr["date"].dt.month
print("extreme share:", round(tr["ext"].mean(), 4), "| high:", (tr["rpm"] > 5).sum(), "low:", (tr["rpm"] < 1).sum())

groups = {
    "equipment": tr["equipment"],
    "dow": tr["dow"],
    "month": tr["month"],
    "distance": pd.cut(tr["distance"], [0, 250, 500, 1000, 2000, 4000]),
    "quote_signal": pd.qcut(tr["quote_signal"], 5, duplicates="drop"),
    "weight": pd.qcut(tr["weight"], 5, duplicates="drop"),
}
for name, g in groups.items():
    print("\n", name)
    print(tr.groupby(g, observed=True)["ext"].mean().round(4).to_string())