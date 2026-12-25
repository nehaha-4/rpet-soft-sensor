"""Early warning: learn how healthy equipment behaves, then watch for slow departures.

For each monitored signal a ridge model predicts the value a healthy line would show under
the present settings and load. The gap between reading and prediction is averaged over about
an hour. Instruments also drift slowly for harmless reasons, so the gap is measured against
its own typical level over the past days, not against zero. The threshold comes from healthy
history. Watching starts once two days of data exist.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .simulator import PER_HOUR

DAY = 24 * PER_HOUR


@dataclass(frozen=True)
class Channel:
    signal: str
    fault: str
    message: str
    two_sided: bool = False


CHANNELS = (
    Channel("filter_dp", "filter", "Melt filter clogging: plan a screen change"),
    Channel("heater_duty", "heater", "Barrel heater losing power: check the heater bands"),
    Channel("melt_temp", "thermocouple", "Melt temperature reading does not fit the process: check the sensor", True),
)


def _inputs(df, signal):
    settled = df["barrel_set"].ewm(halflife=3).mean()
    if signal == "filter_dp":       # multiplicative, so work in logs
        return np.column_stack([np.log(df["die_pressure"].rolling(4, min_periods=1).mean()),
                                np.log(df["throughput"]), df["screen_hours"]])
    if signal == "heater_duty":
        return np.column_stack([settled, df["throughput"], df["ambient"]])
    return np.column_stack([settled, df["throughput"]])


def _target(df, signal):
    return np.log(df[signal]) if signal == "filter_dp" else df[signal]


class EarlyWarning:
    def __init__(self, halflife=PER_HOUR / 2, headroom=1.15, hold=3):
        self.halflife, self.headroom, self.hold = halflife, headroom, hold

    def fit(self, healthy):
        """First 2/3 of healthy history trains the models, the last 1/3 sets the thresholds."""
        cut = len(healthy) * 2 // 3
        self.models, self.limit = {}, {}
        for c in CHANNELS:
            m = make_pipeline(StandardScaler(), Ridge(1.0))
            train = healthy.iloc[:cut]
            m.fit(_inputs(train, c.signal), _target(train, c.signal))
            self.models[c.signal] = m
        gaps = self._gaps(healthy)
        for c in CHANNELS:
            g = gaps[c.signal]
            late = g.iloc[cut:]
            self.limit[c.signal] = float(self.headroom * (late.abs() if c.two_sided else late).max())
        return self

    def _gaps(self, df):
        gaps = {}
        for c in CHANNELS:
            raw = _target(df, c.signal) - self.models[c.signal].predict(_inputs(df, c.signal))
            usual = raw.rolling(5 * DAY, min_periods=DAY).median().shift(DAY)
            gaps[c.signal] = raw.ewm(halflife=self.halflife).mean() - usual
        return pd.DataFrame(gaps, index=df.index)

    def score(self, df):
        """Per channel, 1.0 means at the alarm threshold. Uses only past and present rows."""
        gaps = self._gaps(df)
        out = pd.DataFrame(index=df.index)
        for c in CHANNELS:
            g = gaps[c.signal]
            out[c.signal] = (g.abs() if c.two_sided else g) / self.limit[c.signal]
        return out

    def alarms(self, df):
        """True where a channel has been over its threshold for `hold` steps in a row."""
        over = self.score(df) > 1
        return over.rolling(self.hold, min_periods=self.hold).sum() == self.hold


class FixedLimits:
    """The usual comparison: one high/low limit per raw signal, set from the same healthy data."""

    def __init__(self, headroom=0.02, hold=3):
        self.headroom, self.hold = headroom, hold

    def fit(self, healthy):
        x = healthy[[c.signal for c in CHANNELS]]
        pad = self.headroom * (x.max() - x.min())
        self.hi, self.lo = x.max() + pad, x.min() - pad
        return self

    def alarms(self, df):
        over = pd.DataFrame({c.signal: (df[c.signal] > self.hi[c.signal]) |
                             (c.two_sided & (df[c.signal] < self.lo[c.signal])) for c in CHANNELS})
        return over.rolling(self.hold, min_periods=self.hold).sum() == self.hold


def first_alarm(alarms, since):
    """(step, channel) of the first alarm at or after `since`, or None."""
    a = alarms[alarms.index >= since]
    hit = a.any(axis=1)
    if not hit.any():
        return None
    step = hit.idxmax()
    return int(step), str(a.loc[step].idxmax())
