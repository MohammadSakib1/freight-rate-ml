import pandas as pd
import train_predict as tp
from sklearn.metrics import mean_absolute_error

train = tp.add_features(pd.read_csv("data/train_test.csv")).sort_values("date").reset_index(drop=True)
base = list(tp.NUM)
sets = {"current": base,
        "+market_index": base + ["market_index"],
        "+both": base + ["market_index", "quote_signal"]}

rows = []
for name, cols in sets.items():
    tp.NUM = cols
    res = {}
    for mth in [6, 8, 9, 10]:
        a = train[train["date"].dt.month < mth]
        b = train[train["date"].dt.month == mth]
        res[f"month {mth}"] = mean_absolute_error(b["posted_rate"], tp.predict(tp.fit(a), b))
    rows.append(pd.Series(res, name=name))
print(pd.DataFrame(rows).round(2))