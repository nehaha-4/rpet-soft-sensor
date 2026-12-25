"""Reproduce every number in the README. Takes a few minutes on a laptop.

    python scripts/run_experiments.py            # all seeds, the README numbers
    python scripts/run_experiments.py --quick    # two seeds each, into results/quick
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rpet_iv.advisor import ResponseModels, advisor_policy  # noqa: E402
from rpet_iv.simulator import (PER_HOUR, SPEC_MIN_IV, after_warmup, fixed_policy,  # noqa: E402
                               operator_policy, simulate)
from rpet_iv.soft_sensor import MODELS, SoftSensor, conformal_offsets  # noqa: E402

DAY = 24 * PER_HOUR
TRAIN, CALIB, TOTAL = 75 * DAY, 90 * DAY, 120
SENSOR_SEEDS = range(1, 11)        # ten independent 120-day histories
TUNE_SEEDS = range(101, 106)       # used only to choose margins and the fixed setpoint
TEST_SEEDS = range(301, 311)       # used once, for the reported advisor results
MARGINS = [0.003, 0.006, 0.009, 0.012, 0.015, 0.018]
FIXED = [(a, b) for a in (160, 163, 166, 169, 172) for b in (274, 277, 280, 283)]


def rmse(a, b):
    return float(np.sqrt(np.nanmean((np.asarray(a) - np.asarray(b)) ** 2)))


def sensor_run(seed):
    h = after_warmup(simulate(TOTAL, seed))
    train = h[h.index < TRAIN]
    calib = (h.index >= TRAIN) & (h.index < CALIB)
    test = h.index >= CALIB
    truth = h["true_iv"][test]
    out = {"last_lab_value": rmse(h["last_lab_reported"][test], truth)}
    series = None
    for kind in MODELS:
        s = SoftSensor(kind).fit(train)
        raw = s.model.predict(s.make_features(h))
        out[kind] = rmse(raw[test], truth)
        pred = s.predict(h)
        out[kind + "+lab"] = rmse(pred[test], truth)
        if kind == "physics_ridge":
            half, _ = conformal_offsets(pred[calib], h["lab_iv"][calib])
            out["coverage_true"] = float(np.mean(np.abs(pred[test] - truth) <= half))
            lab = h["lab_iv"][test]
            ok = lab.notna()
            out["coverage_lab"] = float(np.mean(np.abs(pred[test] - lab)[ok] <= half))
            out["half_width"] = float(half)
            low_truth = truth < SPEC_MIN_IV
            for name, est in (("sensor", pred[test]), ("lab", h["last_lab_reported"][test])):
                out[f"recall_{name}"] = float(np.mean((est < SPEC_MIN_IV)[low_truth]))
                out[f"false_alarm_{name}"] = float(np.mean((est < SPEC_MIN_IV)[~low_truth]))
            if seed == 1:
                series = pd.DataFrame({"true_iv": truth, "soft_sensor": pred[test],
                                       "lab_iv": h["lab_iv"][test],
                                       "last_lab": h["last_lab_reported"][test]}).round(5)
    return out, series


@lru_cache
def trained_models():
    h = after_warmup(simulate(90, 1))
    return SoftSensor().fit(h), ResponseModels().fit(h)


def plant_run(job):
    name, param, seed, days = job
    if name == "operator":
        policy = operator_policy
    elif name == "fixed":
        policy = lambda d: fixed_policy(*param)  # noqa: E731
    else:
        policy = advisor_policy(*trained_models(), margin=param)
    r = after_warmup(simulate(days, seed, policy))
    kg = r["throughput"]
    return dict(policy=name, param=str(param), seed=seed,
                kwh_per_kg=float(np.average(r["true_kwh_per_kg"], weights=kg)),
                off_spec_pct=float(100 * np.average(r["true_iv"] < SPEC_MIN_IV, weights=kg)),
                mean_iv=float(r["true_iv"].mean()), dryer=float(r["dryer_set"].mean()),
                barrel=float(r["barrel_set"].mean()))


def main(quick=False):
    k = 2 if quick else None
    sensor_seeds, tune_seeds, test_seeds = SENSOR_SEEDS[:k], TUNE_SEEDS[:k], TEST_SEEDS[:k]
    out = ROOT / "results" / ("quick" if quick else "")
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(sensor_run, sensor_seeds))
        sensor = pd.DataFrame([r for r, _ in runs], index=pd.Index(sensor_seeds, name="seed"))
        sensor.to_csv(out / "sensor_by_seed.csv")
        runs[0][1].to_csv(out / "sensor_trace_seed1.csv")
        print(sensor.mean().round(5).to_string())

        options = [("operator", None)] + [("fixed", p) for p in FIXED] + [("advisor", m) for m in MARGINS]
        tune = pd.DataFrame(pool.map(plant_run, [(n, p, s, 30) for n, p in options for s in tune_seeds]))
        tune.to_csv(out / "tuning_runs.csv", index=False)
        t = tune.groupby(["policy", "param"])[["kwh_per_kg", "off_spec_pct"]].mean()
        print(t.round(4).to_string())
        limit = t.loc["operator", "kwh_per_kg"].iloc[0]

        def best(policy):
            # best quality among options that use no more energy than the operators did
            ok = t.loc[policy][t.loc[policy]["kwh_per_kg"] <= limit]
            return ok["off_spec_pct"].idxmin()

        chosen = {"operator": "None", "fixed": best("fixed"), "advisor": best("advisor")}
        print("chosen on tuning seeds:", chosen)
        test = pd.DataFrame(pool.map(plant_run, [(n, p, s, 30) for n, p in options for s in test_seeds]))
        test.to_csv(out / "test_runs.csv", index=False)

    summary = {"sensor_mean": sensor.mean().to_dict(), "sensor_sd": sensor.std().to_dict(),
               "chosen": chosen, "policies": {}}
    base = test[test.policy == "operator"].set_index("seed")
    for name, param in chosen.items():
        r = test[(test.policy == name) & (test.param == param)].set_index("seed")
        saving = 100 * (1 - r.kwh_per_kg / base.kwh_per_kg)
        summary["policies"][name] = dict(
            kwh_per_kg=r.kwh_per_kg.mean(), off_spec_pct=r.off_spec_pct.mean(),
            saving_pct=saving.mean(), saving_min=saving.min(), saving_max=saving.max(),
            seeds_with_less_off_spec=int((r.off_spec_pct < base.off_spec_pct).sum()),
            dryer=r.dryer.mean(), barrel=r.barrel.mean())
    f = test.groupby(["policy", "param"])[["kwh_per_kg", "off_spec_pct"]].mean().reset_index()
    summary["frontier"] = f.to_dict("records")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f.round(4).to_string())
    print(json.dumps(summary["policies"], indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    main(parser.parse_args().quick)
