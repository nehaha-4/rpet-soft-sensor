"""Setpoint advisor: the lowest-energy dryer and barrel settings that keep IV in spec."""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .simulator import (BARREL_RANGE, COLUMNS, DRYER_RANGE, HOPPER_KG, LAB_DELAY, LAB_EVERY,
                        PER_HOUR, SPEC_MIN_IV)

GRID = np.array([(a, b) for a in np.arange(DRYER_RANGE[0], DRYER_RANGE[1] + 0.1, 1.0)
                 for b in np.arange(BARREL_RANGE[0], BARREL_RANGE[1] + 0.1, 1.0)])


def _state(df):
    """Settings and conditions only. Die pressure is left out on purpose: it is an effect
    of the settings, so holding it fixed while changing them would be wrong. Barrel uses the
    setpoint, not the melt thermocouple, whose drift would dilute the learned effect."""
    slow = df[["dryer_temp", "throughput", "humidity", "dew_point"]].rolling(4 * PER_HOUR, min_periods=1).mean()
    return np.column_stack([slow["dryer_temp"], df["barrel_set"].rolling(6, min_periods=1).mean(),
                            HOPPER_KG / slow["throughput"], slow["humidity"], slow["dew_point"]])


class ResponseModels:
    """How IV and energy respond to the settings, learned from history."""

    def fit(self, df):
        def quad():
            return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                                 StandardScaler(), RidgeCV(np.logspace(-2, 3, 11)))
        has = df["lab_iv"].notna()
        self.iv = quad().fit(_state(df)[has], df.loc[has, "lab_iv"])
        # Stay inside settings the plant has actually run. Outside them the fitted curves
        # are extrapolating, and the optimizer will go looking for their mistakes.
        lo = df[["dryer_set", "barrel_set"]].quantile(0.02).to_numpy()
        hi = df[["dryer_set", "barrel_set"]].quantile(0.98).to_numpy()
        self.grid = GRID[((GRID >= lo) & (GRID <= hi)).all(axis=1)]
        hourly = df.iloc[::PER_HOUR]
        x = np.column_stack([hourly["dryer_temp"], hourly["barrel_set"], 1000 / hourly["throughput"],
                             hourly["ambient"]])
        self.energy = quad().fit(x, hourly["kwh_per_kg"])
        return self


def advisor_policy(sensor, response, margin, every=6, max_move=(3.0, 2.0)):
    """Every 30 min: estimate IV now, project it for each candidate, take the cheapest safe one.

    `margin` (dL/g) is held above the spec limit to cover sensor error and feed changes.
    """
    def factory(_):
        memory = dict(bias=0.0)
        look = 5 * PER_HOUR
        grid = response.grid

        def act(obs):
            if obs.i < look + LAB_DELAY or obs.i % every:
                return obs.dryer_set, obs.barrel_set
            start = max(0, obs.i - look - LAB_EVERY - LAB_DELAY)
            df = pd.DataFrame(obs.rows[start:obs.i], columns=COLUMNS)
            raw = sensor.model.predict(sensor.make_features(df))
            # lab results that have arrived since the last decision
            for s in range(obs.i - LAB_DELAY - every + 1, obs.i - LAB_DELAY + 1):
                lab = df["lab_iv"].iloc[s - start]
                if np.isfinite(lab):
                    memory["bias"] += sensor.weight * (lab - raw[s - start] - memory["bias"])
            iv_now = raw[-1] + memory["bias"]
            here = _state(df)[-1]
            steady = np.repeat(here[None], len(grid), axis=0)      # dryer change fully arrived
            steady[:, :2] = grid
            barrels = np.unique(grid[:, 1])
            soon = np.repeat(here[None], len(barrels), axis=0)     # only the barrel has changed
            soon[:, 1] = barrels
            effect = response.iv.predict(np.vstack([here, steady, soon]))
            iv = iv_now + effect[1:len(grid) + 1] - effect[0]
            iv_soon = iv_now + effect[len(grid) + 1:] - effect[0]
            q, amb = df["throughput"].iloc[-6:].mean(), df["ambient"].iloc[-1]
            kwh = response.energy.predict(np.column_stack([
                grid, np.full(len(grid), 1000 / q), np.full(len(grid), amb)]))
            safe = iv >= SPEC_MIN_IV + margin
            best = grid[np.argmin(np.where(safe, kwh, np.inf))] if safe.any() else grid[np.argmax(iv)]
            # The dryer takes hours to act; the barrel takes minutes. If IV would be short before
            # the dryer catches up, cover the gap with the hottest barrel that is still safe.
            ok = barrels[(iv_soon >= SPEC_MIN_IV + margin) & (barrels <= best[1])]
            best = np.array([best[0], ok.max() if len(ok) else barrels.min()])
            move = np.clip(best - (obs.dryer_set, obs.barrel_set), -np.array(max_move), max_move)
            return obs.dryer_set + move[0], obs.barrel_set + move[1]
        return act
    return factory
