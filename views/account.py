"""Home, reports, history, accounts and admin pages."""
import altair as alt
import pandas as pd
import streamlit as st

from rpet_iv import public_data, report
from rpet_iv.simulator import TRUTH, Fault, after_warmup, simulate
from store import MIN_PASSWORD, Refused
from views.plant import BLUE, MARGINS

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

def me():
    return st.session_state.get("user")


def store():
    return st.session_state["store"]


@st.cache_data(show_spinner="Writing the report...", max_entries=20, ttl=3600)
def make_report(table, quality, sensors, time, low, high, batches, title, source):
    r = report.analyse(table, quality, sensors, time, low, high, batches)
    blocks = report.build(r, title, source)
    return report.to_html(blocks), report.to_pdf(blocks), report.summary(r)


def downloads(page, pdf, title, key):
    name = "".join(c if c.isalnum() else "-" for c in title).strip("-").lower() or "report"
    a, b, _ = st.columns([1, 1, 3])
    a.download_button("Download PDF", pdf, f"{name}.pdf", "application/pdf", type="primary", width="stretch", key=key + "p")
    b.download_button("Download web page", page, f"{name}.html", "text/html", width="stretch", key=key + "w")


def home():
    st.title("Plant quality monitor")
    st.write("Turns plant data into a plain answer: is quality slipping, when did it start, and what changed.")
    user = me()
    saved = store().reports(user) if user else []
    if saved:
        last = saved[0]
        s = last["summary"]
        before = next((r["summary"] for r in saved[1:] if r["summary"]["quality"] == s["quality"]
                       and (r["summary"]["low"], r["summary"]["high"]) == (s["low"], s["high"])), None)
        st.subheader("Latest report: " + report.nice(last["title"]).replace("$", r"\$"))
        a, b, c, d = st.columns(4)
        # Limits are needed for this number to mean anything.
        if s["limits_given"]:
            a.metric("Outside the limits", f"{s['outside_pct']:.1f}%",
                     f"{s['outside_pct'] - before['outside_pct']:+.1f} points" if before else None,
                     delta_color="inverse", border=True)
        else:
            a.metric("Outside the limits", "Not set", border=True)
        b.metric("Average " + report.nice(s["quality"]), report.num(s["average"]), border=True)
        c.metric("Results checked", f"{s['results']:,}", border=True)
        d.metric("Saved reports" + (", all users" if user.is_admin else ""), len(saved), border=True)
        if s["main_link"]:
            st.write(f"The strongest link with poor quality was **{report.nice(s['main_link'])}**.")
        same = [r for r in reversed(saved) if r["summary"]["quality"] == s["quality"] and r["summary"]["limits_given"]
                and (r["summary"]["low"], r["summary"]["high"]) == (s["low"], s["high"])]
        if len(same) > 1:
            t = pd.DataFrame([{"Order": k, "Saved": r["created"][:16], "Outside": r["summary"]["outside_pct"],
                               "Report": r["title"]} for k, r in enumerate(same, 1)])
            st.altair_chart(alt.Chart(t).mark_line(point=alt.OverlayMarkDef(size=80, color=BLUE), color=BLUE).encode(
                x=alt.X("Order:O", title="Saved reports with the same limits, oldest first", axis=alt.Axis(labelAngle=0)), y=alt.Y("Outside:Q", title="Outside the limits, %"),
                tooltip=["Report", "Saved", alt.Tooltip("Outside:Q", format=".1f")]).properties(height=240), width="stretch")
    elif user:
        st.info("You have no saved reports yet. Make your first one from a built-in example or your own file.")
    if st.button("Make a report", type="primary", icon=":material/add_chart:"):
        st.switch_page(st.session_state["pages"]["new"])
    st.subheader("What the AI has been tested to do")
    tested = [("Estimate error", "60% lower", "than relying on the last lab value. Simulated line."),
              ("Rejected plastic", "13.0% → 5.3%", "with the suggested settings. Simulated line."),
              ("Clogged filter", "12 h warning", "before it becomes a problem. Simulated line."),
              ("Estimate error", "51% lower", "than the last lab value. Real refinery data.")]
    for box, (name, number, note) in zip(st.columns(4), tested):
        with box.container(border=True, height="stretch"):
            st.markdown(f"{name}\n#### {number}\n:gray[{note}]")
    st.caption("New to this? Open **How it works** in the menu.")


def new_report():
    st.title("New report")
    st.write("Give it a table of plant readings. It draws the graphs and explains what happened, when, "
             "and what changed at the same time.")
    source = st.radio("Data", list(EXAMPLES), index=1, horizontal=True)
    kind, table, name, raw = EXAMPLES[source], None, source, None
    try:
        if kind:
            table = example(kind)
            st.caption(ABOUT[kind])
        else:
            st.caption("CSV or Excel, one row per time. It needs one quality column (blanks are fine) and at least one "
                       "sensor column. Leave out any sensor that is really another quality result. It is kept only if you save the report.")
            up = st.file_uploader("Plant data file", type=["csv", "xlsx"])
            if up:
                table, name, raw = report.read_table(up, up.name), up.name, up.getvalue()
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
            title = st.text_input("Report name", f"{name.rsplit('.', 1)[0]} report", max_chars=120, key=key + "n")
            page, pdf, summary = make_report(table, quality, sensors, time, low, high, batches, title or "Report",
                                             f"Source: {name}.")
            if me():
                keep = st.checkbox("Keep the data file with the report", True, key=key + "k") if raw else False
                if st.button("Save this report", type="primary", icon=":material/save:"):
                    store().save_report(me(), title, summary, page, pdf, name if keep else None, raw if keep else None)
                    st.success("Saved. Find it under Saved reports.")
            else:
                st.caption("Sign in to save reports.")
            downloads(page, pdf, title, "new")
            st.iframe(page, height=1400)
    except report.DataProblem as problem:
        st.error(str(problem))
    except Refused as problem:
        show_error(problem)
    except OSError as problem:
        st.error(f"The example data could not be downloaded: {problem}")

def show_error(problem):
    st.error(str(problem), icon=":material/block:")


def saved_reports():
    st.title("Saved reports")
    rows = store().reports(me())
    if not rows:
        return st.info("Nothing saved yet. Make a report, then press Save.")
    label = {r["id"]: f"{r['title']} ({r['created'][:16]}{', ' + r['owner'] if me().is_admin else ''})" for r in rows}
    look, versus = st.tabs(["Open a report", "Compare two reports"])
    with look:
        table = pd.DataFrame([{"Report": r["title"], "Saved (UTC)": r["created"][:16], "Owner": r["owner"],
                               "Quality column": r["summary"]["quality"], "Covers": r["summary"]["covers"],
                               "Outside limits": f"{r['summary']['outside_pct']:.1f}%" if r["summary"]["limits_given"] else "No limits"}
                              for r in rows])
        st.dataframe(table if me().is_admin else table.drop(columns="Owner"), hide_index=True, width="stretch")
        pick = st.selectbox("Report", list(label), format_func=label.get)
        try:
            r = store().report(me(), pick)
        except Refused as e:
            return show_error(e)
        downloads(r["html"], r["pdf"], r["title"], f"saved{pick}")
        a, b, _ = st.columns([1, 1, 3])
        if r["file"]:
            a.download_button("Original data file", r["file"], r["file_name"], width="stretch")
        with b.popover("Delete", width="stretch"):
            st.write("This removes the report and its data file for good.")
            if st.button("Delete this report", type="primary"):
                store().delete_report(me(), pick)
                st.rerun()
        st.iframe(r["html"], height=1400)
    with versus:
        if len(rows) < 2:
            return st.info("Save at least two reports to compare them.")
        a, b = st.columns(2)
        ids = list(label)
        old = a.selectbox("Earlier report", ids, index=1, format_func=label.get)
        new = b.selectbox("Later report", ids, index=0, format_func=label.get)
        if old == new:
            return st.info("Choose two different reports.")
        by = {r["id"]: r["summary"] for r in rows}
        x, y = by[old], by[new]
        for line in report.compare(x, y):
            st.markdown("- " + line.replace("$", r"\$"))
        if x["quality"] == y["quality"]:
            names = {"outside_pct": "Outside limits, %", "average": "Average", "lowest": "Lowest", "highest": "Highest",
                     "spread": "Typical spread", "results": "Results", "periods": "Separate bad periods"}
            if not (x["limits_given"] and y["limits_given"] and (x["low"], x["high"]) == (y["low"], y["high"])):
                del names["outside_pct"], names["periods"]
            st.dataframe(pd.DataFrame([{"Measure": n, "Earlier": report.num(x[k]), "Later": report.num(y[k])}
                                       for k, n in names.items()]), hide_index=True, width="stretch")


def activity():
    st.title("Activity history")
    st.caption("Everything done by every user." if me().is_admin else "Everything done with your account.")
    rows = pd.DataFrame(store().activity(me()))
    if len(rows):
        rows.columns = ["Time (UTC)", "Who", "Action", "Detail"]
        kinds = st.multiselect("Show only", sorted(rows["Action"].unique()), placeholder="All actions")
        if kinds:
            rows = rows[rows["Action"].isin(kinds)]
        st.dataframe(rows, hide_index=True, width="stretch", height=560)


def my_account():
    st.title("My account")
    st.write(f"Signed in as **{me().name}** ({me().role}).")
    with st.form("password", clear_on_submit=True, width=440):
        old = st.text_input("Current password", type="password")
        new = st.text_input("New password", type="password", help=f"At least {MIN_PASSWORD} characters")
        again = st.text_input("New password again", type="password")
        if st.form_submit_button("Change password", type="primary"):
            try:
                if new != again:
                    raise Refused("The two new passwords are different.")
                st.session_state["user"] = store().change_own_password(me(), old, new)
                st.success("Password changed.")
            except Refused as e:
                show_error(e)


def users():
    st.title("Users")
    everyone = store().users(me())
    st.dataframe(pd.DataFrame([{"Name": u.name, "Role": u.role, "Access": "Active" if u.active else "Blocked"}
                               for u in everyone]), hide_index=True, width="stretch")
    add, change = st.columns(2, gap="large")
    with add.form("add", clear_on_submit=True):
        st.subheader("Add a user")
        name = st.text_input("Name")
        password = st.text_input("First password", type="password", help=f"At least {MIN_PASSWORD} characters")
        role = st.selectbox("Role", ["user", "admin"], help="An admin sees every report and can change these settings.")
        if st.form_submit_button("Add", type="primary"):
            try:
                store().add_user(me(), name.strip(), password, role)
                st.rerun()
            except Refused as e:
                show_error(e)
    with change.container(border=True):
        st.subheader("Change a user")
        u = st.selectbox("User", everyone, format_func=lambda u: u.name)
        role = st.selectbox("New role", ["user", "admin"], index=int(u.is_admin), key=f"role{u.id}")
        active = st.toggle("Can sign in", u.active, key=f"active{u.id}")
        password = st.text_input("New password (leave empty to keep)", type="password", key=f"pw{u.id}")
        if st.button("Save changes", type="primary"):
            try:
                store().change_user(me(), u.id, role, active, password or None)
                st.rerun()
            except Refused as e:
                show_error(e)
    st.caption("Changing a user signs them out everywhere.")


def ai_settings():
    st.title("AI settings")
    now = store().settings()
    with st.form("ai_settings_form", width=620):
        level = st.slider("How far a signal must drift before a warning", 1.0, 2.5, float(now["warning_level"]), 0.1,
                          help="Lower warns earlier but gives more false alarms. Testing chose 1.6.")
        margin = st.select_slider("Safety margin for suggested settings, dL/g", MARGINS, now["advisor_margin"],
                                  help="Higher means less rejected plastic but slightly more energy. Testing chose 0.009.")
        guests = st.toggle("Let visitors look around without signing in", now["guests"],
                           help="Visitors can try the examples and make reports, but cannot save anything.")
        if st.form_submit_button("Save", type="primary"):
            store().save_settings(me(), warning_level=round(level, 1), advisor_margin=margin, guests=guests)
            st.rerun()
    st.caption("These apply to the simulated line for every user. Changes are written to the activity history.")
