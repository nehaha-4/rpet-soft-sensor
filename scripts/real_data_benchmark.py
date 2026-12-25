"""Test the same method on real refinery data: the debutanizer column benchmark.

Seven process sensors, 2,394 samples, target = butane in the bottom product. All values are
scaled to 0-1 by the data's authors (Fortuna et al., Control Eng. Practice 13, 2005).
The published file has already shifted the target back by 8 samples to undo the analyzer delay.
So on the plant, the value on row t would be known only 8 rows later, and it is treated that way.

To copy the rPET situation, the model may see one target value in every ten rows. It is scored
on all rows of the final 37%. Every choice (model, features, update weight) is made inside
the training period.

    python scripts/real_data_benchmark.py
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rpet_iv.soft_sensor import bias_update, conformal_offsets  # noqa: E402

URL = ("https://raw.githubusercontent.com/mimikousi/sample_data/"
       "4b6c95896f32f44f01bc1425d5a2595beb1e55eb/debutanizer/debutanizer_data.txt")
SHA256 = "03ce599a6bac1239558cb475f6e81a26e431981ac7ece3c1825c7bdaf53471d8"
DELAY, EVERY, TRAIN_END, FIT_END = 8, 10, 1500, 1125
WINDOWS = {"now": [1], "short history": [1, 6, 12], "long history": [1, 6, 12, 24, 48]}


def load():
    path = ROOT / "data" / "debutanizer_data.txt"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(urllib.request.urlopen(URL, timeout=60).read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise SystemExit("The data file does not match the expected version.")
    a = np.loadtxt(path, skiprows=5)
    return pd.DataFrame(a, columns=["top_temp", "top_pressure", "reflux", "flow_next", "tray6_temp",
                                    "bottom_temp_a", "bottom_temp_b", "butane"])


def features(df, windows):
    x = df.drop(columns="butane")
    return np.column_stack([x.rolling(w, min_periods=1).mean() for w in windows])


def build(kind):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 13)))
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                                         min_samples_leaf=10, random_state=0)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    df = load()
    y = df["butane"].to_numpy()
    n = len(y)
    row = np.arange(n)
    lab = np.where(row % EVERY == 0, y, np.nan)
    seen = np.isfinite(lab)
    hold = pd.Series(lab).shift(DELAY).ffill().to_numpy()

    valid = seen & (row >= FIT_END + DELAY) & (row < TRAIN_END)
    tried = []
    for wname, windows in WINDOWS.items():
        x = features(df, windows)
        for kind in ("ridge", "boosting"):
            raw = build(kind).fit(x[seen & (row < FIT_END)], y[seen & (row < FIT_END)]).predict(x)
            for w in (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0):
                p = bias_update(raw, lab, w, DELAY)
                tried.append((rmse(p[valid], y[valid]), wname, kind, w, p))
    best = min(tried, key=lambda t: t[0])
    _, wname, kind, w, p_fit = best

    # Interval from the validation rows, then refit on the whole training period and test once.
    half, _ = conformal_offsets(p_fit[valid], y[valid])
    x = features(df, WINDOWS[wname])
    fit = seen & (row < TRAIN_END)
    raw = build(kind).fit(x[fit], y[fit]).predict(x)
    pred = bias_update(raw, lab, w, DELAY)
    test = row >= TRAIN_END
    out = dict(rows=n, test_rows=int(test.sum()), labels_used=int(fit.sum()),
               chosen=dict(features=wname, model=kind, update_weight=w), validation_rmse=best[0],
               rmse_training_mean=rmse(np.full(test.sum(), y[fit].mean()), y[test]),
               rmse_hold_last=rmse(hold[test], y[test]), rmse_model_only=rmse(raw[test], y[test]),
               rmse_with_update=rmse(pred[test], y[test]),
               coverage_90=float(np.mean(np.abs(pred - y)[test] <= half)), half_width=float(half))
    (ROOT / "results" / "real_data.json").write_text(json.dumps(out, indent=1))
    pd.DataFrame({"row": row[test], "actual": y[test], "soft_sensor": pred[test],
                  "last_lab": hold[test]}).round(5).to_csv(ROOT / "results" / "real_data_trace.csv", index=False)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
