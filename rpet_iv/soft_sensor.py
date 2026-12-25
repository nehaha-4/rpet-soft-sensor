"""IV soft sensors trained on lab samples, with a delay-aware bias update."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .simulator import HOPPER_KG, LAB_DELAY, PER_HOUR


INPUTS = ["dryer_temp", "melt_temp", "throughput", "die_pressure", "screw_torque", "dew_point", "humidity"]


def features(df):
    """Trailing features only, so row t never uses anything measured after t."""
    df = df[INPUTS]
    fast = df.rolling(4, min_periods=1).mean()          # 20 min
    slow = df.rolling(4 * PER_HOUR, min_periods=1).mean()
    f = pd.DataFrame(index=df.index)
    f["dryer_temp_4h"] = slow["dryer_temp"]
    f["residence_h"] = HOPPER_KG / slow["throughput"]
    f["dew_point"] = fast["dew_point"]
    f["humidity_4h"] = slow["humidity"]
    f["melt_temp"] = fast["melt_temp"]
    f["throughput"] = fast["throughput"]
    f["die_pressure"] = fast["die_pressure"]
    f["screw_torque"] = fast["screw_torque"]
    return f


def physics_features(df):
    """Same signals, reshaped the way a power-law melt behaves.

    log(viscosity) is linear in log(pressure), log(torque), log(throughput) and 1/T, so a
    linear model on these terms can learn the viscosity-to-IV relation. Every coefficient
    is fitted from data; none is copied from the simulator.
    """
    f = features(df)
    g = f.drop(columns=["die_pressure", "screw_torque", "throughput", "melt_temp"])
    g["log_pressure"] = np.log(f["die_pressure"])
    g["log_torque"] = np.log(f["screw_torque"])
    g["log_throughput"] = np.log(f["throughput"])
    g["inv_melt_temp"] = 1000 / (f["melt_temp"] + 273.15)
    return g


MODELS = {
    "ridge": (features, lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 13)))),
    "boosting": (features, lambda: HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=15, random_state=0)),
    "physics_ridge": (physics_features, lambda: make_pipeline(
        StandardScaler(), RidgeCV(np.logspace(-3, 3, 13)))),
}


def bias_update(raw, lab, weight, delay=LAB_DELAY):
    """Shift predictions by a running average of past lab errors.

    A sample taken at step s changes the output only from step s + delay, when the
    lab result would actually have arrived.
    """
    raw, lab = np.asarray(raw), np.asarray(lab)
    out, bias = raw.copy(), 0.0
    for i in range(len(raw)):
        s = i - delay
        if s >= 0 and np.isfinite(lab[s]):
            bias += weight * (lab[s] - raw[s] - bias)
        out[i] = raw[i] + bias
    return out


class SoftSensor:
    def __init__(self, kind="physics_ridge", weight=None):
        self.make_features, build = MODELS[kind]
        self.kind, self.model, self.weight = kind, build(), weight

    def fit(self, df, tune_weight=True):
        """Fit on lab rows. The bias weight is picked on the last 25% of training time."""
        x = self.make_features(df)
        y = df["lab_iv"]
        has = y.notna()
        if tune_weight:
            cut = df.index[int(len(df) * 0.75)]
            early, late = has & (df.index < cut), has & (df.index >= cut)
            self.model.fit(x[early], y[early])
            raw = self.model.predict(x)
            err = {w: np.sqrt(np.mean((bias_update(raw, y, w)[late] - y[late]) ** 2))
                   for w in (0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6)}
            self.weight = min(err, key=err.get)
        self.model.fit(x[has], y[has])
        return self

    def predict(self, df):
        raw = self.model.predict(self.make_features(df))
        return bias_update(raw, df["lab_iv"], self.weight or 0.0)


def conformal_offsets(pred, lab, coverage=0.90):
    """Split-conformal half-width (two-sided) and lower offset (one-sided)."""
    err = np.asarray(lab) - np.asarray(pred)
    err = err[np.isfinite(err)]
    n = len(err)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return np.quantile(np.abs(err), level, method="higher"), np.quantile(-err, level, method="higher")


REASONS = {
    "log_pressure": "Melt thickness (pressure and torque)", "log_torque": "Melt thickness (pressure and torque)",
    "inv_melt_temp": "Melt temperature", "log_throughput": "Throughput",
    "dryer_temp_4h": "Dryer temperature", "residence_h": "Time in the dryer",
    "dew_point": "Dryer air dew point", "humidity_4h": "Air humidity",
}


def explain_change(sensor, df, step, hours=4):
    """Split the change in the estimate over the last `hours` into its causes, in dL/g.

    The model is linear, so the split is exact: the parts add up to the whole change. It says
    what moved the estimate. It does not prove what caused the change in the plant.
    """
    if sensor.kind != "physics_ridge":
        raise ValueError("explain_change needs the physics_ridge model")
    x = sensor.make_features(df)
    raw = sensor.model.predict(x)
    final = bias_update(raw, df["lab_iv"], sensor.weight or 0.0)
    now = df.index.get_loc(step)
    then = max(0, now - hours * PER_HOUR)
    scale, ridge = sensor.model[0].scale_, sensor.model[-1].coef_
    parts = pd.Series((x.iloc[now] - x.iloc[then]) / scale * ridge, index=x.columns)
    parts = parts.groupby(REASONS).sum()
    parts["Lab correction"] = (final - raw)[now] - (final - raw)[then]
    return parts.sort_values(key=np.abs, ascending=False)
