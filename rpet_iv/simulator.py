"""Simulated rPET line: dryer hopper -> extruder -> die. One row every 5 minutes.

All feed changes, sensor faults and noise are drawn in advance from the seed, so two
control policies run with the same seed face exactly the same conditions.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import physics as ph

STEP_MIN = 5
PER_HOUR = 60 // STEP_MIN
HOPPER_KG = 4500.0
MELT_VOLUME_MIN = 5.0          # melt residence at 1000 kg/h
SPEC_MIN_IV = 0.72             # dL/g, assumed product limit
DRYER_RANGE = (140.0, 175.0)
BARREL_RANGE = (274.0, 292.0)
LAB_EVERY = 4 * PER_HOUR
LAB_DELAY = int(1.5 * PER_HOUR)
LAB_SD = 0.005
WARMUP = 24 * PER_HOUR


FILTER_TRIP_BAR = 60.0          # the line stops when the melt filter reaches this


@dataclass(frozen=True)
class Fault:
    """kind: "filter" (clogs early), "heater" (bands lose power) or "thermocouple" (melt
    reading drifts). It starts `start_h` hours after warm-up and fully develops in `hours`."""
    kind: str
    start_h: float
    hours: float
    size: float = 1.0

    def progress(self, i):
        t = (i - WARMUP) / PER_HOUR - self.start_h
        return float(np.clip(t / self.hours, 0, 1))


@dataclass
class Observation:
    """What a controller may see at step i: data up to and including step i - 1."""
    i: int
    rows: list
    last_lab: float
    dryer_set: float
    barrel_set: float


def _ar1(rng, n, sd, hours):
    phi = np.exp(-1 / (hours * PER_HOUR))
    e = rng.normal(0, sd * np.sqrt(1 - phi**2), n)
    x = np.empty(n)
    x[0] = rng.normal(0, sd)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def _blocks(rng, n, lo_h, hi_h, draw):
    out, i = np.empty(n), 0
    while i < n:
        k = int(rng.uniform(lo_h, hi_h) * PER_HOUR)
        out[i:i + k] = draw()
        i += k
    return out


def disturbances(days, seed):
    rng = np.random.default_rng(seed)
    n = int(days * 24 * PER_HOUR) + WARMUP
    hours = np.arange(n) / PER_HOUR
    humidity = np.clip(60 + 12 * np.sin(2 * np.pi * (hours - 4) / 24) + _ar1(rng, n, 9, 48), 20, 95)
    d = dict(
        humidity=humidity,
        ambient=24 - 5 * np.sin(2 * np.pi * (hours - 4) / 24) + _ar1(rng, n, 2.5, 48),
        dew_point=-38 + _ar1(rng, n, 3.5, 20),
        feed_iv=_blocks(rng, n, 8, 20, lambda: np.clip(rng.normal(0.790, 0.012), 0.755, 0.825)),
        contamination=_blocks(rng, n, 8, 20, lambda: rng.gamma(2.0, 0.006)),
        throughput=_blocks(rng, n, 12, 36, lambda: rng.uniform(850, 1100)),
        pressure_drift=_ar1(rng, n, 0.04, 24 * 10),
        melt_bias=_ar1(rng, n, 1.0, 24 * 10),
        melt_offset=_ar1(rng, n, 1.0, 6),
    )
    wet = _blocks(rng, n, 8, 20, lambda: rng.lognormal(0, 0.25))
    d["feed_moisture"] = 2800 * wet * (1 + 0.012 * (humidity - 60))
    d["noise"] = rng.normal(size=(n, 8))
    d["shift"] = np.column_stack([
        _blocks(rng, n, 8, 8.01, lambda: rng.normal(0, 4.0)),
        _blocks(rng, n, 8, 8.01, lambda: rng.normal(0, 2.5)),
    ])
    # A separate stream, so adding these sensors left every earlier draw unchanged.
    extra = np.random.default_rng([seed, 7])
    d["equipment_noise"] = extra.normal(size=(n, 2))
    d["heater_wander"] = _ar1(extra, n, 1.5, 12)
    d["screen_hours"] = (hours + extra.uniform(0, 72)) % 72      # screens changed every 3 days
    return d


def operator_policy(d):
    """Shift-to-shift habits plus a manual nudge when the last lab result looks low or high."""
    def act(obs):
        nudge = 0.0
        if np.isfinite(obs.last_lab):
            nudge = 5.0 if obs.last_lab < 0.728 else (-3.0 if obs.last_lab > 0.750 else 0.0)
        s = d["shift"][obs.i]
        return 165.0 + s[0] + nudge, 283.0 + s[1]
    return act


def fixed_policy(dryer_c, barrel_c):
    return lambda obs: (dryer_c, barrel_c)


def simulate(days, seed, policy_factory=operator_policy, faults=()):
    """Run the line. `policy_factory(disturbances)` returns act(Observation) -> setpoints."""
    d = disturbances(days, seed)
    act = policy_factory(d)
    n = len(d["humidity"])
    dt = 1 / PER_HOUR
    fed = np.zeros(n + 1)       # kg loaded since start
    dried = np.zeros(n + 1)     # integral of the drying rate
    dryer, barrel = 165.0, 283.0
    dryer_set, barrel_set = dryer, barrel
    rows, labs, last_lab = [], [], np.nan
    loaded = 0
    for i in range(n):
        if labs and i >= labs[0][0]:
            last_lab = labs.pop(0)[1]
        want = act(Observation(i, rows, last_lab, dryer_set, barrel_set))
        dryer_set = float(np.clip(want[0], *DRYER_RANGE))
        barrel_set = float(np.clip(want[1], *BARREL_RANGE))
        dryer += (dryer_set - dryer) * (1 - np.exp(-dt / 0.75))
        barrel += (barrel_set - barrel) * (1 - np.exp(-dt / 0.3))
        q = d["throughput"][i]
        fed[i + 1] = fed[i] + q * dt
        dried[i + 1] = dried[i] + ph.drying_rate(dryer) * dt
        # plug flow: the flake leaving now was loaded one hopper of material ago
        while loaded < i and fed[loaded + 1] <= fed[i + 1] - HOPPER_KG:
            loaded += 1
        moist_in = d["feed_moisture"][loaded]
        moist = ph.moisture_out(moist_in, d["dew_point"][i], dried[i + 1] - dried[loaded])
        grown = {f.kind: f.size * f.progress(i) for f in faults}
        need = 45 + 1.2 * (barrel - 283) + 0.02 * (q - 975) - 0.3 * (d["ambient"][i] - 24) + d["heater_wander"][i]
        duty = need / (1 - 0.7 * grown.get("heater", 0.0))
        shortfall = max(0.0, 1 - 100 / duty) if duty > 0 else 0.0
        duty = min(duty, 100.0)
        melt = barrel - 35 * shortfall + d["melt_offset"][i] + 0.01 * (q - 975)
        iv = ph.extrude_iv(d["feed_iv"][loaded], moist, melt, MELT_VOLUME_MIN * 1000 / q)
        eta = ph.melt_viscosity(iv, melt, d["contamination"][loaded])
        kwh = ph.dryer_energy(dryer, d["ambient"][i], q) + ph.extruder_energy(eta, barrel, dryer, q)
        z, z2 = d["noise"][i], d["equipment_noise"][i]
        clog = grown.get("filter", 0.0)
        fouling = 0.35 * d["screen_hours"][i] / 72 + 4 * np.expm1(3 * clog) / np.expm1(3)
        filter_dp = 25 * (eta / 300) * (q / 1000) ** 0.7 * (1 + fouling)
        lab = np.nan
        if i % LAB_EVERY == 0:
            lab = iv + LAB_SD * z[7]
            labs.append((i + LAB_DELAY, lab))
        rows.append((
            dryer_set, barrel_set,
            dryer + 0.4 * z[0], melt + d["melt_bias"][i] + 10 * grown.get("thermocouple", 0.0) + 0.4 * z[1],
            q * (1 + 0.004 * z[2]),
            60 * (eta / 300) * (q / 1000) ** 0.7 * (1 + d["pressure_drift"][i]) * (1 + 0.01 * z[3]),
            48 * (eta / 300) ** 0.4 * (q / 1000) ** 0.3 * (1 + 0.015 * z[4]),
            d["dew_point"][i] + 0.5 * z[5], d["humidity"][i], d["ambient"][i],
            kwh * (1 + 0.01 * z[6]),
            filter_dp * (1 + 0.02 * z2[0]), duty + 1.0 * z2[1], d["screen_hours"][i],
            lab, last_lab, iv, moist, kwh, melt,
        ))
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.index = pd.Index(np.arange(n) - WARMUP, name="step")
    return df


SENSORS = ["dryer_set", "barrel_set", "dryer_temp", "melt_temp", "throughput", "die_pressure",
           "screw_torque", "dew_point", "humidity", "ambient", "kwh_per_kg",
           "filter_dp", "heater_duty", "screen_hours"]
# Truth columns exist only because this is a simulator. Models must never read them.
TRUTH = ["true_iv", "true_moisture", "true_kwh_per_kg", "true_melt_temp"]
COLUMNS = SENSORS + ["lab_iv", "last_lab_reported"] + TRUTH


def after_warmup(df):
    return df[df.index >= 0]
