"""Early-warning test: lead time, missed faults and false alarms on unseen scenarios.

    python scripts/run_fault_tests.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rpet_iv.early_warning import CHANNELS, EarlyWarning, FixedLimits, first_alarm  # noqa: E402
from rpet_iv.simulator import FILTER_TRIP_BAR, PER_HOUR, Fault, after_warmup, simulate  # noqa: E402

TUNE_HEALTHY = range(401, 407)      # picks how strict each method is
TEST_HEALTHY = range(701, 713)      # twelve 30-day runs with nothing wrong
TEST_FAULTS = range(801, 831)       # thirty runs per fault type
START = 6 * 24                      # hours of normal running before the fault begins
ALLOWED_PER_MONTH = 1.0
FAULT_OF = {c.signal: c.fault for c in CHANNELS}
SIGNAL_OF = {c.fault: c.signal for c in CHANNELS}


def failure_step(df, kind):
    """When the fault becomes a real problem. Uses simulator truth, for scoring only."""
    if kind == "filter":                    # filter pressure reaches the trip point
        bad = df["filter_dp"] >= FILTER_TRIP_BAR
    elif kind == "heater":                  # melt runs 5 C colder than its setpoint
        bad = df["barrel_set"].ewm(halflife=3).mean() - df["true_melt_temp"] > 5
    else:                                   # reading is wrong by 8 C
        bad = (df["melt_temp"] - df["true_melt_temp"]).abs().rolling(6).mean() > 8
    bad = bad & (bad.index >= START * PER_HOUR)
    return int(bad.idxmax()) if bad.any() else None


def episodes(alarms):
    """Alarm episodes at least 12 hours apart, so one event is not counted many times."""
    count, last = 0, -10**9
    for step in alarms.index[alarms.any(axis=1)]:
        count += step - last > 12 * PER_HOUR
        last = step
    return count


def healthy_run(seed):
    return after_warmup(simulate(30, seed))


def fault_run(job):
    kind, seed = job
    hours = np.random.default_rng(seed).uniform(12, 36)
    return kind, seed, hours, after_warmup(simulate(9, seed, faults=(Fault(kind, START, hours),)))


def main():
    history = after_warmup(simulate(90, 1))
    with ProcessPoolExecutor() as pool:
        tune = list(pool.map(healthy_run, TUNE_HEALTHY))
        healthy = list(pool.map(healthy_run, TEST_HEALTHY))
        faulty = list(pool.map(fault_run, [(c.fault, s) for c in CHANNELS for s in TEST_FAULTS]))

    def strictest(build, options):
        """Most sensitive setting that keeps false alarms within the allowance."""
        for h in options:
            d = build(h).fit(history)
            if np.mean([episodes(d.alarms(x)) for x in tune]) <= ALLOWED_PER_MONTH:
                return h, d
        return h, d

    detectors = {"learned": strictest(lambda h: EarlyWarning(headroom=h), (1.0, 1.15, 1.3, 1.45, 1.6, 1.8, 2.0)),
                 "fixed_limits": strictest(lambda h: FixedLimits(headroom=h), (-0.3, -0.25, -0.2, -0.15, -0.1, -0.05, 0.0, 0.05))}
    rows, summary = [], {}
    for name, (headroom, d) in detectors.items():
        false = [episodes(d.alarms(x)) for x in healthy]
        for kind, seed, hours, df in faulty:
            fail = failure_step(df, kind)
            # Only a new alarm on the right signal counts as a warning.
            alarms = d.alarms(df)
            hit = first_alarm(alarms, START * PER_HOUR)
            signal = SIGNAL_OF[kind]
            right = first_alarm(alarms[[signal]] & ~alarms[[signal]].loc[:START * PER_HOUR].iloc[-1], START * PER_HOUR)
            rows.append(dict(method=name, fault=kind, seed=seed, develops_h=round(hours, 1),
                             lead_h=(fail - right[0]) / PER_HOUR if right and fail else np.nan,
                             first_named=FAULT_OF[hit[1]] if hit else "", reached_failure=fail is not None))
        r = pd.DataFrame([x for x in rows if x["method"] == name])
        r = r[r.reached_failure]
        by = {}
        for kind, g in r.groupby("fault"):
            warned = g.lead_h > 0
            by[kind] = dict(runs=len(g), warned_before_failure=int(warned.sum()),
                            median_lead_h=float(g.lead_h.where(warned, 0).median()),
                            first_alarm_named_right_cause=int((g.first_named == kind).sum()))
        summary[name] = dict(headroom=headroom, false_alarms_per_30_days=float(np.mean(false)), faults=by)
    out = ROOT / "results"
    pd.DataFrame(rows).to_csv(out / "fault_runs.csv", index=False)
    (out / "faults.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
