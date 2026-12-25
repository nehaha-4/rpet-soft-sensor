"""Streamlit dashboard.   streamlit run app.py"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from rpet_iv.advisor import ResponseModels, advisor_policy
from rpet_iv import public_data, report
from rpet_iv.early_warning import CHANNELS, EarlyWarning
from rpet_iv.simulator import (PER_HOUR, SPEC_MIN_IV, TRUTH, Fault, after_warmup, fixed_policy, operator_policy,
                               simulate)
from rpet_iv.soft_sensor import SoftSensor, conformal_offsets, explain_change

DAY = 24 * PER_HOUR
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#d03b3b"
RESULTS = Path(__file__).parent / "results"
HEADROOM = json.loads((RESULTS / "faults.json").read_text())["learned"]["headroom"]
LIVE_START = 7 * DAY            # a week of history before the live view begins
FAULTS = {"Clogging melt filter": "filter", "Failing barrel heater": "heater",
          "Faulty melt temperature sensor": "thermocouple", "Nothing wrong": None}
SIGNALS = {"filter_dp": "Melt filter", "heater_duty": "Barrel heater", "melt_temp": "Melt temperature sensor"}

st.set_page_config(page_title="rPET quality soft sensor", layout="wide")


@st.cache_resource(show_spinner="Training on 90 simulated days...")
def models():
    h = after_warmup(simulate(90, 1))
    fit = h[h.index < 75 * DAY]
    sensor = SoftSensor().fit(fit)
    calib = h.index >= 75 * DAY
    half, _ = conformal_offsets(sensor.predict(h)[calib], h["lab_iv"][calib])
    return sensor, ResponseModels().fit(h), half, EarlyWarning(headroom=HEADROOM).fit(h)


@st.cache_data(show_spinner="Running the simulated plant...")
def run(policy, days, seed, margin=0.012, dryer=166, barrel=280):
    sensor, response = models()[:2]
    factory = {"operator": operator_policy,
               "fixed": lambda d: fixed_policy(dryer, barrel),
               "advisor": advisor_policy(sensor, response, margin)}[policy]
    df = after_warmup(simulate(days, seed, factory))
    df["soft_sensor"] = sensor.predict(df)
    df["day"] = df.index / DAY
    return df


@st.cache_data(show_spinner="Preparing the live run...")
def live_run(fault, seed):
    sensor, watch = models()[0], models()[3]
    faults = (Fault(fault, LIVE_START / PER_HOUR + 4, 20),) if fault else ()
    df = after_warmup(simulate(9, seed, faults=faults))
    # Every column below looks only backwards, so row t is what a live system would show at t.
    df["soft_sensor"] = sensor.predict(df)
    df["day"] = df.index / DAY
    return df, watch.score(df), watch.alarms(df)


def reasons_chart(parts):
    p = parts[parts.abs() >= 0.0003].head(5).rename_axis("reason").reset_index(name="change")
    if p.empty:
        return st.write("No meaningful change in this period.")
    p["direction"] = np.where(p["change"] < 0, "Lowers the estimate", "Raises the estimate")
    base = alt.Chart(p).encode(
        y=alt.Y("reason:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        x=alt.X("change:Q", title="Effect on estimated IV, dL/g"))
    st.altair_chart(base.mark_bar(size=16).encode(
        color=alt.Color("direction:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Lowers the estimate", "Raises the estimate"], range=[ORANGE, BLUE])),
        tooltip=["reason", alt.Tooltip("change:Q", format="+.4f")]).properties(height=120 + 34 * len(p)),
        width="stretch")


def why(df, step, hours=4):
    parts = explain_change(models()[0], df, step, hours)
    total = parts.sum()
    word = "fell" if total < 0 else "rose"
    lead = parts[np.sign(parts) == np.sign(total)]
    st.write(f"Over the last {hours} hours the estimate **{word} by {abs(total):.4f} dL/g**. "
             f"Main reason: **{lead.index[0].lower() if len(lead) else 'no single one'}**.")
    reasons_chart(parts)


def score(df):
    kg = df["throughput"]
    return (np.average(df["true_kwh_per_kg"], weights=kg),
            100 * np.average(df["true_iv"] < SPEC_MIN_IV, weights=kg))


def lines(df, series, title, spec=False, band=None):
    """series: {column: (label, colour)}"""
    d = df.iloc[::3]
    long = d.melt("day", list(series), "column", "value").dropna()
    long["series"] = long["column"].map({k: v[0] for k, v in series.items()})
    scale = alt.Scale(domain=[v[0] for v in series.values()], range=[v[1] for v in series.values()])
    x = alt.X("day:Q", title="Day", scale=alt.Scale(nice=False))
    y = alt.Y("value:Q", title=title, scale=alt.Scale(zero=False))
    layers = []
    if band:
        b = pd.DataFrame({"day": d["day"], "lo": d["soft_sensor"] - band, "hi": d["soft_sensor"] + band})
        layers.append(alt.Chart(b).mark_area(opacity=0.15, color=BLUE).encode(
            x=x, y=alt.Y("lo:Q", title=title, scale=alt.Scale(zero=False)), y2="hi:Q"))
    layers.append(alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=x, y=y, color=alt.Color("series:N", scale=scale, title=None, legend=alt.Legend(orient="top")),
        tooltip=["series", alt.Tooltip("day:Q", format=".2f"), alt.Tooltip("value:Q", format=".4f")]))
    if spec:
        rule = pd.DataFrame({"y": [SPEC_MIN_IV], "label": [f"Spec minimum {SPEC_MIN_IV}"]})
        layers.append(alt.Chart(rule).mark_rule(color=RED, strokeDash=[5, 4]).encode(y="y:Q"))
        layers.append(alt.Chart(rule).mark_text(color=RED, align="left", dx=4, dy=10).encode(
            y="y:Q", x=alt.value(0), text="label"))
    return alt.layer(*layers).properties(height=330)


st.title("Recycled plastic quality monitor")
st.caption("The recycled plastic line is simulated, and its 0.72 limit is an assumption. Real data is labelled where it is used.")

start, plant, live, compare, own, evidence = st.tabs(
    ["Start here", "Live plant", "Quality estimate", "Best settings", "Report on your data", "Test results"])

with start:
    left, right = st.columns(2, gap="large")
    left.subheader("The problem")
    left.markdown("""
A factory melts used drink bottles and turns them into new plastic. Good plastic is made of **long chains** of
molecules. Water and too much heat cut the chains, and then new bottles crack.

The factory measures chain length with a lab test called **IV** (intrinsic viscosity). Higher is stronger.
In this project, anything under **0.72** is a reject.

The lab tests only **once every 4 hours**, and the answer takes 90 minutes. A lot of bad plastic can be made in between.
""")
    right.subheader("What this project does")
    right.markdown("""
It is like cooking soup. You taste it now and then, but you can also watch the steam and the bubbles.

1. **Estimates quality every 5 minutes** from pressure, temperature and motor effort, without waiting for the lab.
2. **Warns early** when a machine part starts to fail.
3. **Suggests settings** that keep quality up without extra energy.
4. **Writes a report** on any plant data file you give it.
""")
    st.subheader("Try it in this order")
    st.markdown("""
- **Live plant:** press Start. A hidden fault begins 4 hours in. Watch for the warning.
- **Quality estimate:** compare the blue line (the estimate) with the green line (the truth). The orange steps are what the lab knew.
- **Best settings:** compare the adviser with how operators would run the line.
- **Report on your data:** use a real example or upload your own file.
""")
    with st.expander("Where does the data come from?"):
        st.markdown("The recycled plastic line is a **simulation**: a small program that copies how such a line behaves. "
                    "No company data is used. The table below compares its numbers with published ones.")
        st.markdown((RESULTS.parent / "docs" / "REAL_VALUES.md").read_text(encoding="utf-8").split("\n", 2)[2])



def move_live():
    s = st.session_state
    if s.get("live_on"):
        s.live_at = min(s.live_at + s.live_speed * PER_HOUR // 2, 9 * DAY - 1)
        if s.live_at == 9 * DAY - 1:
            s.live_on = False


@st.fragment(run_every=1.0)
def live_view(fault, seed):
    move_live()
    df, danger, alarms = live_run(fault, seed)
    at = st.session_state.live_at
    now = df.loc[at]
    clock = at - LIVE_START
    st.write(f"**Plant clock: {clock // PER_HOUR} h {clock % PER_HOUR * 5:02d} min** "
             f"({'running' if st.session_state.live_on else 'paused'})")
    # Only alarms that have already happened by this moment, never later ones.
    so_far = alarms.loc[LIVE_START:at]
    found = [(int(so_far[c.signal].idxmax()), c.message) for c in CHANNELS if so_far[c.signal].any()]
    for step, message in sorted(found):
        h = (step - LIVE_START) / PER_HOUR
        st.warning(f"{message}. First seen at {h:.1f} h.", icon=":material/warning:")
    if now.soft_sensor < SPEC_MIN_IV:
        st.error("Estimated quality is below the limit.", icon=":material/error:")
    if not found and now.soft_sensor >= SPEC_MIN_IV:
        st.success("No warnings.", icon=":material/check_circle:")
    left, right = st.columns([2, 1])
    window = df.loc[max(0, at - DAY):at]
    left.altair_chart(lines(window, {"soft_sensor": ("Soft sensor", BLUE),
                                     "last_lab_reported": ("Last lab result", ORANGE)},
                            "IV, dL/g", spec=True).properties(height=260), width="stretch")
    with right:
        st.metric("Estimated IV", f"{now.soft_sensor:.3f} dL/g", f"{now.soft_sensor - SPEC_MIN_IV:+.3f} vs limit")
        for col, name in SIGNALS.items():
            level = float(danger.at[at, col])
            st.progress(float(np.clip(level, 0, 1)), text=f"{name}: {max(level, 0):.0%} of alarm level")
    why(df.loc[max(0, at - 2 * DAY):at], at)


with plant:
    st.session_state.setdefault("live_at", LIVE_START + 6)
    st.session_state.setdefault("live_on", False)

    def restart():
        st.session_state.live_at = LIVE_START + 6

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1], vertical_alignment="bottom")
    fault = FAULTS[c1.selectbox("Hidden fault, starting 4 hours in", list(FAULTS), on_change=restart)]
    c2.selectbox("Plant hours per second", [1, 2, 4], key="live_speed", format_func=lambda v: f"{v / 2:g}")
    if c3.button("Pause" if st.session_state.live_on else "Start", type="primary", width="stretch"):
        st.session_state.live_on = not st.session_state.live_on
        st.rerun()
    c4.button("Restart", on_click=restart, width="stretch")
    live_view(fault, 11)

with live:
    c1, c2 = st.columns([1, 3])
    seed = c1.number_input("Feed scenario", 1, 9999, 42, help="Each number is a different run of feed lots and weather.")
    c1.write("The lab measures quality (IV) every 4 hours and reports 90 minutes later. "
             "The soft sensor is a model that estimates it every 5 minutes from pressure, motor effort and temperatures.")
    df = run("operator", 10, int(seed))
    half = models()[2]
    now = df.iloc[-1]
    c1.metric("Estimated IV now", f"{now.soft_sensor:.3f} dL/g", f"{now.soft_sensor - SPEC_MIN_IV:+.3f} vs limit")
    c1.metric("Last lab result", f"{now.last_lab_reported:.3f} dL/g")
    show_truth = c1.checkbox("Show the true IV (only a simulator knows it)", True)
    s = {"soft_sensor": ("Soft sensor", BLUE), "last_lab_reported": ("Last lab result", ORANGE)}
    if show_truth:
        s["true_iv"] = ("True IV", AQUA)
    c2.altair_chart(lines(df, s, "IV, dL/g", spec=True, band=half), width="stretch")
    c2.caption(f"Shaded band: 90% prediction interval for a lab result, ±{half:.4f} dL/g.")
    st.subheader("Why did the estimate change?")
    pick = st.slider("Moment to explain, day", 0.5, 9.9, 6.6, 0.1)
    why(df, int(pick * DAY))
    st.caption("The model is linear, so these parts add up exactly to the change. They show what moved the "
               "estimate, not proof of the cause in the plant.")
    with st.expander("Sensor signals behind the estimate"):
        for col, name in [("die_pressure", "Die pressure, bar"), ("melt_temp", "Melt temperature, °C"),
                          ("dryer_temp", "Dryer temperature, °C")]:
            st.altair_chart(lines(df, {col: (name, BLUE)}, name).properties(height=170), width="stretch")

EXAMPLES = {"Upload my own file": None, "Real plastic moulding": "moulding", "Real refinery column": "refinery",
            "Simulated plastic line": "simulated"}


ABOUT = {
    "moulding": "1,000 real batches of moulded polypropylene parts. A light part means the mould did not fill. Batches with "
                "no usable parts have no weight. The researchers changed the settings on purpose. The 5.3 g limit is only an "
                "example. Pérez-González et al. 2026, CC BY 4.0.",
    "refinery": "Measured on a real refinery column. The aim is to keep butane low. All values are scaled 0 to 1, and the 0.6 "
                "limit is only an example. Fortuna et al. 2005.",
    "simulated": "Made by this project's simulator, with a filter that starts clogging on day 13."}
LOW, HIGH = {"simulated": 0.72, "moulding": 5.3}, {"refinery": 0.6}


@st.cache_data(show_spinner="Loading the example...")
def example(kind):
    if kind in ("refinery", "moulding"):
        return getattr(public_data, kind)()
    df = after_warmup(simulate(20, 33, faults=(Fault("filter", 300, 24),)))
    df.index = pd.date_range("2026-01-05", periods=len(df), freq="5min", name="time")
    return df.drop(columns=[*TRUTH, "last_lab_reported", "kwh_per_kg", "screen_hours"]).reset_index()


with own:
    st.write("Give it a table of plant readings. It draws the graphs and explains what happened, when, "
             "and what changed at the same time.")
    source = st.radio("Data", list(EXAMPLES), index=1, horizontal=True)
    kind, table, name = EXAMPLES[source], None, source
    try:
        if kind:
            table = example(kind)
            st.caption(ABOUT[kind])
        else:
            st.caption("CSV or Excel, one row per time. It needs one quality column (blanks are fine) and at least one "
                       "sensor column. Leave out any sensor that is really another quality result. The file is not saved.")
            up = st.file_uploader("Plant data file", type=["csv", "xlsx"])
            if up:
                table, name = report.read_table(up, up.name), up.name
        if table is not None:
            columns = list(table.columns)
            guess = report.guess_time(table)
            numbers = [c for c in columns if c != guess and pd.to_numeric(table[c], errors="coerce").notna().any()]
            if not numbers:
                raise report.DataProblem("No column in this file contains numbers.")
            key = f"{source}-{name}"
            words = ("lab", "quality", "butane", "weight", "iv", "viscosity")
            q0 = next((i for w in words for i, c in enumerate(numbers) if w in str(c).lower().split("_")), 0)
            c1, c2, c3, c4 = st.columns(4)
            time = c1.selectbox("Time column", [None, *columns], index=0 if guess is None else columns.index(guess) + 1,
                                format_func=lambda c: "None, use row numbers" if c is None else str(c), key=key + "t")
            quality = c2.selectbox("Quality column", numbers, index=q0, key=key + "q")
            low = c3.number_input("Lowest acceptable quality", value=LOW.get(kind),
                                  format="%.4g", placeholder="No limit", key=key + "l")
            high = c4.number_input("Highest acceptable quality", value=HIGH.get(kind),
                                   format="%.4g", placeholder="No limit", key=key + "h")
            choices = [c for c in numbers if c not in (quality, time)]
            sensors = st.multiselect("Sensor columns", choices, default=choices, key=key + "s" + str(quality))
            batches = st.checkbox("Each row is a separate batch, not the next moment in time", kind == "moulding", key=key + "b")
            with st.spinner("Writing the report..."):
                page = report.render(report.analyse(table, quality, sensors, time, low, high, batches),
                                     title="Plant data report", source=f"Source: {name}.")
            st.download_button("Download the report", page, "plant-report.html", "text/html", type="primary")
            st.caption("Open the downloaded file in a browser. To make a PDF, print it and choose Save as PDF.")
            st.iframe(page, height=1400)
    except report.DataProblem as problem:
        st.error(str(problem))
    except OSError as problem:
        st.error(f"The example data could not be downloaded: {problem}")

with compare:
    st.write("Three ways of running the line, on exactly the same incoming plastic and weather. "
             "The adviser changes the dryer and barrel temperatures every 30 minutes. Off-spec means rejected plastic.")
    c1, c2, c3, c4 = st.columns(4)
    seed2 = c1.number_input("Feed scenario ", 1, 9999, 77)
    margin = c2.select_slider("Advisor safety margin, dL/g", [0.003, 0.006, 0.009, 0.012, 0.015, 0.018], 0.012)
    dryer = c3.slider("Fixed dryer setpoint, °C", 158, 174, 163)
    barrel = c4.slider("Fixed barrel setpoint, °C", 277, 289, 277)
    if st.button("Run 10 days", type="primary"):
        st.session_state["compare"] = (int(seed2), margin, dryer, barrel)
    if "compare" in st.session_state:
        sd, m, a, b = st.session_state["compare"]
        runs = {"Operator habits": run("operator", 10, sd), "Fixed setpoint": run("fixed", 10, sd, 0.0, a, b),
                "Advisor": run("advisor", 10, sd, m)}
        for box, (name, r) in zip(st.columns(3), runs.items()):
            kwh, off = score(r)
            box.metric(name + ": off-spec", f"{off:.1f}%")
            box.caption(f"{kwh:.4f} kWh/kg")
        joined = pd.DataFrame({"day": runs["Advisor"]["day"], **{k: r["true_iv"] for k, r in runs.items()}})
        colours = {"Operator habits": AQUA, "Fixed setpoint": ORANGE, "Advisor": BLUE}
        st.altair_chart(lines(joined, {k: (k, c) for k, c in colours.items()}, "True IV, dL/g", spec=True),
                        width="stretch")
        st.altair_chart(lines(runs["Advisor"], {"dryer_set": ("Dryer setpoint", BLUE)}, "Dryer, °C")
                        .properties(height=170), width="stretch")
        st.altair_chart(lines(runs["Advisor"], {"barrel_set": ("Barrel setpoint", BLUE)}, "Barrel, °C")
                        .properties(height=170), width="stretch")
        st.caption("One 10-day scenario is noisy. The Test results tab averages ten 30-day scenarios.")

with evidence:
    if not (RESULTS / "summary.json").exists():
        st.info("Run `python scripts/run_experiments.py` first.")
    else:
        res = json.loads((RESULTS / "summary.json").read_text())
        names = {"last_lab_value": "Hold last lab value", "boosting+lab": "Gradient boosting + lab update",
                 "ridge+lab": "Ridge + lab update", "physics_ridge+lab": "Physics-shaped ridge + lab update"}
        t = pd.DataFrame({"model": list(names.values()), "rmse": [res["sensor_mean"][k] for k in names]})
        st.subheader("How far off is the estimate? Shorter is better")
        base = alt.Chart(t).encode(y=alt.Y("model:N", sort="x", title=None, axis=alt.Axis(labelLimit=300)),
                                   x=alt.X("rmse:Q", title="RMSE, dL/g (lower is better)"))
        st.altair_chart(base.mark_bar(color=BLUE, size=13) + base.mark_text(align="left", dx=5).encode(
            text=alt.Text("rmse:Q", format=".4f")), width="stretch")
        st.subheader("Energy used and plastic rejected, ten new 30-day runs")
        f = pd.DataFrame(res["frontier"])
        f["policy"] = f["policy"].map({"operator": "Operator habits", "fixed": "Fixed setpoint", "advisor": "Advisor"})
        st.altair_chart(alt.Chart(f).mark_circle(size=110, opacity=1).encode(
            x=alt.X("kwh_per_kg:Q", title="kWh per kg", scale=alt.Scale(zero=False)),
            y=alt.Y("off_spec_pct:Q", title="Off-spec product, %"),
            color=alt.Color("policy:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Advisor", "Fixed setpoint", "Operator habits"],
                                            range=[BLUE, ORANGE, AQUA])),
            tooltip=["policy", "param", alt.Tooltip("kwh_per_kg:Q", format=".4f"),
                     alt.Tooltip("off_spec_pct:Q", format=".1f")]).properties(height=380), width="stretch")
        st.caption("Lower left is better. Each dot is one setting of one policy.")
        st.subheader("Early warning: hours of notice before the fault became a problem")
        faults = json.loads((RESULTS / "faults.json").read_text())
        label = {"filter": "Clogging filter", "heater": "Failing heater", "thermocouple": "Faulty sensor"}
        method = {"learned": "Learned model", "fixed_limits": "Fixed limits"}
        st.dataframe(pd.DataFrame([{
            "Fault": label[k], "Method": method[m], "Warned in time": f"{v['warned_before_failure']} of {v['runs']}",
            "Median notice, hours": round(v["median_lead_h"], 1)}
            for k in label for m in method for v in [faults[m]["faults"][k]]]), hide_index=True, width="stretch")
        st.caption(f"False alarms per 30 healthy days: {faults['learned']['false_alarms_per_30_days']:.1f} for the "
                   f"learned model, {faults['fixed_limits']['false_alarms_per_30_days']:.1f} for fixed limits.")
        st.subheader("Same method on real refinery data")
        real = json.loads((RESULTS / "real_data.json").read_text())
        trace = pd.read_csv(RESULTS / "real_data_trace.csv")
        r1, r2, r3 = st.columns(3)
        r1.metric("Hold last lab value, RMSE", f"{real['rmse_hold_last']:.3f}")
        r2.metric("Model alone, RMSE", f"{real['rmse_model_only']:.3f}")
        r3.metric("Model with lab update, RMSE", f"{real['rmse_with_update']:.3f}")
        long = trace.melt("row", ["actual", "soft_sensor"], "column", "value")
        long["series"] = long["column"].map({"actual": "Measured butane", "soft_sensor": "Soft sensor"})
        st.altair_chart(alt.Chart(long).mark_line(strokeWidth=2).encode(
            x=alt.X("row:Q", title="Sample number", scale=alt.Scale(zero=False, nice=False)),
            y=alt.Y("value:Q", title="Butane content, scaled 0 to 1"),
            color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Soft sensor", "Measured butane"], range=[BLUE, AQUA])),
            tooltip=["series", "row", alt.Tooltip("value:Q", format=".3f")]).properties(height=320), width="stretch")
        st.caption("Debutanizer column benchmark, Fortuna et al. 2005: measurements from a real refinery column. "
                   "This tests the method, not the rPET model itself.")
        st.subheader("Does real plastic behave the way the simulation assumes?")
        pla = public_data.pla_speed_trial()
        pla["Barrel"] = pla["barrel"].map(lambda t: f"{t:.0f} °C barrel")
        st.altair_chart(alt.Chart(pla).mark_circle(size=90, opacity=1).encode(
            x=alt.X("feed_rate:Q", title="Machine speed, grams per hour", scale=alt.Scale(zero=False)),
            y=alt.Y("molar_mass:Q", title="Chain length (molar mass, kg/mol)", scale=alt.Scale(zero=False)),
            color=alt.Color("Barrel:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["276 °C barrel", "281 °C barrel"], range=[BLUE, ORANGE])),
            tooltip=["Barrel", "feed_rate", alt.Tooltip("molar_mass:Q", format=".1f")]).properties(height=320), width="stretch")
        st.caption("Real lab results from one extrusion trial of PLA, a different plastic (McMorrow et al. 2023, CC BY 4.0). "
                   "Slower running means more time in the heat, and the chains came out shorter. The hotter barrel also gave "
                   "shorter chains. The simulator uses the same rule. This supports the rule, not its exact numbers.")
