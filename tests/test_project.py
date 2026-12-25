import numpy as np
import pandas as pd
import pytest

from rpet_iv import physics as ph
from rpet_iv import public_data, report
from rpet_iv.advisor import ResponseModels, advisor_policy
from rpet_iv.early_warning import EarlyWarning, first_alarm
from rpet_iv.simulator import (LAB_DELAY, PER_HOUR, TRUTH, Fault, after_warmup, disturbances, fixed_policy,
                               simulate)
from rpet_iv.soft_sensor import MODELS, SoftSensor, bias_update, conformal_offsets, explain_change


@pytest.fixture(scope="module")
def history():
    return after_warmup(simulate(30, 3))


def test_iv_and_molar_mass_round_trip():
    assert ph.mn_to_iv(ph.iv_to_mn(0.78)) == pytest.approx(0.78)


def test_physics_moves_the_right_way():
    assert ph.moisture_out(3000, -40, 5) < ph.moisture_out(3000, -40, 4)
    assert ph.extrude_iv(0.78, 100, 283, 5) < ph.extrude_iv(0.78, 30, 283, 5) < 0.78
    assert ph.extrude_iv(0.78, 30, 290, 5) < ph.extrude_iv(0.78, 30, 278, 5)
    assert ph.melt_viscosity(0.76, 283, 0) > ph.melt_viscosity(0.72, 283, 0)


def test_same_seed_gives_every_policy_the_same_feed():
    a, b = disturbances(3, 9), disturbances(3, 9)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    pd.testing.assert_frame_equal(simulate(2, 9), simulate(2, 9))


def test_lab_result_is_not_visible_before_it_is_reported():
    df = simulate(3, 4)
    s = int(np.flatnonzero(df["lab_iv"].notna())[5])
    value = df["lab_iv"].iloc[s]
    assert df["last_lab_reported"].iloc[s + LAB_DELAY - 1] != value
    assert df["last_lab_reported"].iloc[s + LAB_DELAY] == value


def test_bias_update_waits_for_the_lab():
    raw, lab = np.zeros(100), np.full(100, np.nan)
    lab[10] = 1.0
    out = bias_update(raw, lab, 0.5)
    assert np.all(out[:10 + LAB_DELAY] == 0)
    assert out[10 + LAB_DELAY] == 0.5


@pytest.mark.parametrize("kind", MODELS)
def test_predictions_use_no_future_data_and_no_truth(history, kind):
    sensor = SoftSensor(kind).fit(history.iloc[:6000])
    before = sensor.predict(history)
    changed = history.copy()
    cut = 7000
    changed.iloc[cut:] = changed.iloc[cut:] * 1.3
    changed[TRUTH] = -999.0
    np.testing.assert_allclose(sensor.predict(changed)[:cut], before[:cut], atol=1e-9)


def test_sensor_beats_holding_the_last_lab_value(history):
    sensor = SoftSensor().fit(history.iloc[:6000])
    late = history.iloc[6000:]
    err = sensor.predict(history)[6000:] - late["true_iv"]
    hold = late["last_lab_reported"] - late["true_iv"]
    assert np.sqrt((err**2).mean()) < np.sqrt((hold**2).mean())


def test_conformal_interval_covers():
    rng = np.random.default_rng(0)
    half, _ = conformal_offsets(np.zeros(500), rng.normal(size=500), 0.9)
    assert np.mean(np.abs(rng.normal(size=20000)) <= half) == pytest.approx(0.9, abs=0.03)


def test_advisor_stays_inside_settings_the_plant_has_run(history):
    response = ResponseModels().fit(history)
    sensor = SoftSensor().fit(history)
    run = after_warmup(simulate(2, 5, advisor_policy(sensor, response, 0.009)))
    for col in ("dryer_set", "barrel_set"):
        assert run[col].min() >= history[col].min() - 1e-9
        assert run[col].max() <= history[col].max() + 1e-9


def test_drier_hotter_dryer_costs_energy_and_raises_iv():
    cool, hot = (after_warmup(simulate(4, 8, lambda d, t=t: fixed_policy(t, 280))) for t in (158, 170))
    assert hot["true_iv"].mean() > cool["true_iv"].mean()
    assert hot["true_kwh_per_kg"].mean() > cool["true_kwh_per_kg"].mean()


@pytest.fixture(scope="module")
def watch():
    return EarlyWarning(headroom=1.6).fit(after_warmup(simulate(90, 1)))


@pytest.mark.parametrize("kind,signal", [("filter", "filter_dp"), ("heater", "heater_duty"),
                                         ("thermocouple", "melt_temp")])
def test_early_warning_names_the_right_fault(watch, kind, signal):
    df = after_warmup(simulate(8, 21, faults=(Fault(kind, 144, 24),)))
    step, channel = first_alarm(watch.alarms(df), 144 * PER_HOUR)
    assert channel == signal
    assert step > 144 * PER_HOUR


def test_early_warning_ignores_the_future_and_the_truth(watch):
    df = after_warmup(simulate(6, 22))
    changed = df.copy()
    changed.iloc[1200:] = changed.iloc[1200:] * 1.3
    changed[TRUTH] = -999.0
    a, b = watch.score(df).iloc[:1200], watch.score(changed).iloc[:1200]
    pd.testing.assert_frame_equal(a, b)


def test_thermocouple_fault_leaves_the_plant_itself_alone():
    a, b = simulate(3, 5), simulate(3, 5, faults=(Fault("thermocouple", 10, 10),))
    np.testing.assert_array_equal(a["true_iv"], b["true_iv"])
    assert not np.array_equal(a["melt_temp"], b["melt_temp"])


def test_reasons_add_up_to_the_change(history):
    sensor = SoftSensor().fit(history.iloc[:6000])
    pred = sensor.predict(history)
    parts = explain_change(sensor, history, 7000, hours=4)
    assert parts.sum() == pytest.approx(pred[7000] - pred[7000 - 4 * PER_HOUR], abs=1e-9)


def small_plant():
    """200 hours. A hotter melt lowers quality from hour 120 to 139, and a sensor freezes at 160."""
    rng = np.random.default_rng(0)
    n = 200
    temp = 280 + rng.normal(0, 1, n)
    temp[120:140] += 12
    flow = 50 + rng.normal(0, 1, n)
    quality = 0.75 - 0.004 * (temp - 280) + rng.normal(0, 0.001, n)
    flow[160:190] = flow[160]
    return pd.DataFrame({"time": pd.date_range("2026-01-01", periods=n, freq="h").astype(str),
                         "melt_temp": temp, "flow": flow, "quality": quality})


def test_report_finds_when_why_and_the_frozen_sensor():
    r = report.analyse(small_plant(), "quality", ["melt_temp", "flow"], "time", low=0.72)
    assert len(r["events"]) == 1
    event = r["events"][0]
    assert str(event["start"]) == "2026-01-06 00:00:00" and event["results"] == 20
    assert event["reasons"][0]["sensor"] == "melt_temp" and event["reasons"][0]["up"]
    assert [m["sensor"] for m in r["moves"] if m["kind"] == "stuck"] == ["flow"]


def test_report_does_not_invent_causes():
    df = small_plant()
    df["quality"] = np.random.default_rng(1).normal(0.75, 0.01, len(df))
    r = report.analyse(df, "quality", ["melt_temp", "flow"], "time", low=0.73)
    assert r["model"] is None and "do not predict" in r["why_no_model"]


def test_report_escapes_names_and_handles_messy_files():
    df = small_plant().rename(columns={"flow": "<script>x</script> $a$"})
    df["quality"] = df["quality"].astype(object)
    df.loc[3, "quality"] = "broken"
    df.loc[5, "time"] = "not a time"
    df = pd.concat([df, df.iloc[[10]]])
    r = report.analyse(df, "quality", ["melt_temp", "<script>x</script> $a$"], "time", low=0.72)
    page = report.to_html(report.build(r))
    assert "<script>" not in page
    assert len(r["notes"]) == 3


@pytest.mark.parametrize("change", [dict(sensors=[]), dict(low=0.8, high=0.7), dict(quality="empty")])
def test_report_explains_bad_input(change):
    df = small_plant().assign(empty=np.nan)
    args = dict(quality="quality", sensors=["melt_temp"], time="time", low=0.72, high=None) | change
    with pytest.raises(report.DataProblem):
        report.analyse(df, **args)


def test_real_moulding_data_gives_a_useful_report():
    df = public_data.moulding()
    r = report.analyse(df, "part_weight", [c for c in df if c != "part_weight"], low=5.3, batches=True)
    assert len(df) == 1000 and r["labs"] == 739
    assert r["model"]["error"] < 0.75 * r["model"]["plain"]
    assert "Sensors that behaved unusually</h2>" not in report.to_html(report.build(r))
