"""Turn a plant data file into a plain-language report: what happened, when, and why it may have.

Works on any table with one quality column (it may be mostly empty, as lab results are) and
some sensor columns. Nothing here is specific to the simulator.
"""
import base64
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Table
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MIN_LABS = 40            # fewer results than this and no model is trained
MAX_ROWS = 200_000
BLUE, ORANGE, RED = "#257de0", "#f47230", "#d03b3b"

# General process knowledge for PET lines, matched on column names. Offered as things to
# check, never as findings.
HINTS = [
    (("dew",), 1, "Damp drying air leaves water in the flakes, and water cuts the polymer chains. Check the dryer's desiccant and seals."),
    (("dryer", "drying"), -1, "Cooler drying leaves more water in the flakes, and water cuts the polymer chains. Check the dryer heater and its setpoint."),
    (("melt_temp", "melt temp", "barrel"), 1, "Overheated plastic breaks down. Check the heater settings and the temperature sensor."),
    (("filter", "screen"), 1, "A rising filter pressure usually means the filter is clogging. Plan a screen change."),
    (("heater",), 1, "A heater working harder than usual may be losing power. Check the heater bands."),
    (("die_pressure", "die pressure", "torque"), -1, "Thinner melt needs less pressure and torque. This is usually a sign of lower quality, not its cause."),
    (("throughput", "feed_rate"), 1, "Running faster leaves less time in the dryer."),
    (("humidity",), 1, "Humid weather means wetter flakes going into the dryer."),
]


class DataProblem(ValueError):
    """The file cannot be analysed. The message is written for the person who uploaded it."""


def nice(name):
    return str(name).replace("_", " ").strip()


def num(v):
    return "no value" if v is None or not np.isfinite(v) else f"{v:.4g}"


def hint(name, direction):
    low = str(name).lower()
    for words, sign, text in HINTS:
        if any(w in low for w in words) and sign == direction:
            return text
    return None


def read_table(file, name):
    try:
        df = pd.read_excel(file) if name.lower().endswith((".xlsx", ".xls")) else pd.read_csv(file, sep=None, engine="python")
    except Exception as e:
        raise DataProblem(f"This file could not be read as a table: {e}") from e
    if len(df) > MAX_ROWS:
        raise DataProblem(f"The file has {len(df):,} rows. The limit is {MAX_ROWS:,}.")
    return df


def guess_time(df):
    """The first text or date column that reads as dates, or None."""
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
        if not pd.api.types.is_numeric_dtype(df[c]):
            if pd.to_datetime(df[c].head(200), errors="coerce", format="mixed").notna().mean() > 0.9:
                return c
    return None


def prepare(df, quality, sensors, time=None):
    notes = []
    d = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in [quality, *sensors]})
    for c in d:
        bad = int((d[c].isna() & df[c].notna()).sum())
        if bad:
            notes.append(f"{bad:,} entries in {nice(c)} were not numbers and were ignored.")
    if time is None:
        d.index = pd.RangeIndex(1, len(d) + 1, name="Row")
    else:
        t = pd.to_datetime(df[time], errors="coerce", format="mixed")
        lost = int(t.isna().sum())
        if lost:
            notes.append(f"{lost:,} rows had no readable time and were left out.")
        d.index = pd.DatetimeIndex(t, name="Time")
        d = d[d.index.notna()].sort_index()
        twice = int(d.index.duplicated().sum())
        if twice:
            notes.append(f"{twice:,} rows repeated an earlier time. The first of each was kept.")
            d = d[~d.index.duplicated()]
        gap = d.index.to_series().diff()
        usual = gap.median()
        long = gap[gap > 5 * usual]
        if len(long):
            notes.append(f"The data has {len(long)} gaps. The longest is {long.max()}, ending {when(long.idxmax())}.")
    if d[quality].notna().sum() < 5:
        raise DataProblem(f"{nice(quality)} has fewer than 5 numbers in it, so there is nothing to report on.")
    keep = []
    for c in sensors:
        missing = d[c].isna().mean()
        if missing > 0.5:
            notes.append(f"{nice(c)} is {missing:.0%} empty and was left out.")
        elif d[c].nunique() < 2:
            notes.append(f"{nice(c)} never changes and was left out.")
        else:
            if missing > 0.01:
                notes.append(f"{nice(c)} is {missing:.0%} empty. Gaps were filled with the last reading.")
            keep.append(c)
    if not keep:
        raise DataProblem("No usable sensor columns are left. Choose columns that contain changing numbers.")
    return d, keep, notes


def when(t):
    return f"{t:%d %b %Y %H:%M}" if isinstance(t, pd.Timestamp) else f"row {t:,}"


def span(a, b):
    if a == b:
        return when(a)
    if isinstance(a, pd.Timestamp) and a.date() == b.date():
        return f"{when(a)} to {b:%H:%M}"
    return f"{when(a)} to {when(b)}"


def _smooth(x, windows):
    return pd.concat({w: x.rolling(w, min_periods=1).mean() for w in windows}, axis=1)


def _model(d, quality, sensors, batches):
    """Estimate quality from sensors. Checked on the last 30% of results, which it never saw."""
    lab = d[quality].dropna()
    if len(lab) < MIN_LABS:
        return None, f"There are only {len(lab)} quality results. At least {MIN_LABS} are needed to learn how the sensors relate to quality."
    rows = pd.Series(np.arange(len(d)), index=d.index)[lab.index]
    step = max(1, int(np.median(np.diff(rows))))
    # Separate batches have no memory, so earlier rows say nothing about this one.
    windows = [1] if batches else sorted({1, max(4, step // 4), max(12, step)})
    x = _smooth(d[sensors].ffill().bfill(), windows)
    cut = int(len(lab) * 0.7)
    build = lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 13)))  # noqa: E731
    test = lab.iloc[cut:]
    est = build().fit(x.loc[lab.index[:cut]], lab.iloc[:cut]).predict(x.loc[test.index])
    err = float(np.sqrt(np.mean((est - test) ** 2)))
    plain = float(np.sqrt(np.mean((lab.iloc[:cut].mean() - test) ** 2)))
    if err > 0.9 * plain:
        return None, "The sensors in this file do not predict quality well enough, so no estimate is shown and causes are not ranked by a model."
    full = build().fit(x.loc[lab.index], lab)
    line = pd.Series(full.predict(x), index=d.index)
    coef = pd.Series(full[-1].coef_ / full[0].scale_, index=x.columns)
    return dict(x=x, coef=coef, line=line, error=err, plain=plain, tested=len(test)), None


def _runs(flag, join):
    """Start and end positions of True stretches, joining ones at most `join` apart."""
    pos = np.flatnonzero(flag)
    if not len(pos):
        return []
    cuts = np.flatnonzero(np.diff(pos) > join)
    return list(zip(pos[np.r_[0, cuts + 1]], pos[np.r_[cuts, len(pos) - 1]]))


def _quality_events(d, quality, sensors, low, high, model, batches):
    lab = d[quality].dropna()
    bad = np.zeros(len(lab), bool)
    if low is not None:
        bad |= (lab < low).to_numpy()
    if high is not None:
        bad |= (lab > high).to_numpy()
    good_rows = lab.index[~bad]
    filled = d[sensors].ffill().bfill()
    base = filled.loc[good_rows] if len(good_rows) >= 5 else filled
    usual, spread = base.median(), (base.quantile(0.84) - base.quantile(0.16)) / 2
    spread = spread.where(spread > 0, base.std()).replace(0, np.nan)
    events = []
    for a, b in _runs(bad, 1):
        part = lab.iloc[a:b + 1]
        below = low is not None and part.min() < low
        worst = part.min() if below else part.max()
        i, j = d.index.get_loc(part.index[0]), d.index.get_loc(part.index[-1])
        seen = filled.iloc[i if batches else max(0, i - 3):j + 1].mean()
        z = (seen - usual) / spread
        if model:
            x = model["x"]
            part_x = x.iloc[i:j + 1].mean() - x.loc[good_rows].mean() if len(good_rows) else x.iloc[i:j + 1].mean() * 0
            push = (part_x * model["coef"]).groupby(level=1).sum() * (-1 if below else 1)
            order = push[push > 0].sort_values(ascending=False).index
            order = [c for c in order if push[c] > 0.15 * push[push > 0].sum()]
        else:
            order = [c for c in z.abs().sort_values(ascending=False).index if abs(z[c]) > 1.5]
        reasons = [dict(sensor=c, value=float(seen[c]), usual=float(usual[c]), z=float(z[c]),
                        up=bool(seen[c] > usual[c]), hint=hint(c, 1 if seen[c] > usual[c] else -1))
                   for c in order if np.isfinite(z[c]) and abs(z[c]) > 0.5][:3]
        events.append(dict(start=part.index[0], end=part.index[-1], results=len(part), worst=float(worst),
                           below=below, by=float((low - worst) if below else (worst - high)), reasons=reasons))
    return events, int(bad.sum()), len(lab)


def _sensor_events(d, sensors, limit=6):
    """Sensors that moved far from their own recent level, and sensors that froze."""
    n, out = len(d), []
    recent = max(20, min(n // 5, 600))
    calm = max(3, recent // 60)
    for c in sensors:
        s = d[c].ffill().bfill()
        level = s.rolling(recent, min_periods=recent // 2).median().shift(calm)
        gap = s.rolling(calm).mean() - level
        size = gap.abs().median() * 1.4826
        if size > 0:
            z = gap / size
            for a, b in _runs((z.abs() > 6).to_numpy(), recent // 4):
                if b - a >= calm:
                    k = a + int(np.nanargmax(z.iloc[a:b + 1].abs()))
                    out.append(dict(kind="moved", sensor=c, start=d.index[a], end=d.index[b], z=float(abs(z.iloc[k])),
                                    value=float(s.iloc[k]), usual=float(level.iloc[k]), up=bool(z.iloc[k] > 0),
                                    hint=hint(c, 1 if z.iloc[k] > 0 else -1)))
        same = (s.diff() == 0).to_numpy()
        if same.mean() < 0.2:                       # normally varies, so a flat stretch is odd
            for a, b in _runs(same, 1):
                if b - a >= max(20, n // 200):
                    out.append(dict(kind="stuck", sensor=c, start=d.index[a], end=d.index[b], z=1e3,
                                    value=float(s.iloc[a]), usual=np.nan, up=False, hint=None))
    out.sort(key=lambda e: -e["z"])
    return sorted(out[:limit], key=lambda e: e["start"]), len(out)


def analyse(df, quality, sensors, time=None, low=None, high=None, batches=False):
    """`batches`: each row is a separate batch or part, not the next moment of a running plant."""
    if quality in sensors or time in sensors or time == quality:
        raise DataProblem("The time, quality and sensor columns must all be different.")
    if not sensors:
        raise DataProblem("Choose at least one sensor column.")
    if low is not None and high is not None and low >= high:
        raise DataProblem("The lowest acceptable value must be below the highest.")
    d, sensors, notes = prepare(df, quality, sensors, time)
    given = low is not None or high is not None
    if not given:
        low, high = (float(v) for v in d[quality].quantile([0.05, 0.95]))
    model, why_not = _model(d, quality, sensors, batches)
    events, bad, labs = _quality_events(d, quality, sensors, low, high, model, batches)
    moves, found = ([], 0) if batches else _sensor_events(d, sensors)
    return dict(data=d, quality=quality, sensors=sensors, low=low, high=high, limits_given=given, notes=notes,
                model=model, why_no_model=why_not, events=events, bad=bad, labs=labs, moves=moves, moves_found=found, batches=batches)


# ---------------------------------------------------------------- report


def _thin(s, most=3000):
    return s.iloc[::max(1, len(s) // most)]


def _picture(fig):
    """The same chart twice: SVG for the web page, PNG for the PDF."""
    out = {}
    for kind in ("svg", "png"):
        buf = io.BytesIO()
        fig.savefig(buf, format=kind, bbox_inches="tight", dpi=170)
        out[kind] = buf.getvalue()
    plt.close(fig)
    return out


def _axes(height):
    fig, ax = plt.subplots(figsize=(9.5, height))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _quality_chart(r):
    d, q = r["data"], r["quality"]
    lab = d[q].dropna()
    fig, ax = _axes(3.6)
    dense = len(lab) > 400 and not r["batches"]
    if dense:
        t = _thin(lab)
        ax.plot(t.index, t, color=ORANGE, lw=1.4, label="Measured")
    else:
        ax.plot(lab.index, lab, "o", ms=4.5 if len(lab) < 200 else 2.5, color=ORANGE, label="Measured", zorder=3)
    if r["model"]:
        t = _thin(r["model"]["line"])
        ax.plot(t.index, t, color=BLUE, lw=0.8 if r["batches"] else 1.4, label="Estimated from sensors")
    for v, name in ((r["low"], "Lowest"), (r["high"], "Highest")):
        if v is not None:
            word = "acceptable" if r["limits_given"] else "usual"
            ax.axhline(v, color=RED, lw=1.2, ls="--")
            ax.annotate(f"{name} {word}: {num(v)}", (0.005, v), xycoords=("axes fraction", "data"),
                        xytext=(0, 3), textcoords="offset points", color=RED, fontsize=8.5)
    big = sorted(r["events"], key=lambda e: -e["by"])[:5]
    for e in r["events"]:
        ax.axvspan(e["start"], e["end"], color=RED, alpha=0.10, lw=0)
    numbered = {id(e): k + 1 for k, e in enumerate(sorted(big, key=lambda e: e["start"]))}
    for e in big:
        ax.annotate(str(numbered[id(e)]), (e["start"], 1.0), xycoords=("data", "axes fraction"), ha="center",
                    va="bottom", fontsize=9, color=RED, fontweight="bold")
    ax.set_ylabel(nice(q).replace("$", r"\$"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9)
    return _picture(fig), sorted(big, key=lambda e: e["start"])


def _sensor_chart(r, name, start=None, end=None):
    s = r["data"][name].dropna()
    if start is not None:           # zoom in, with enough either side to show what normal looks like
        a, b = r["data"].index.get_indexer([start, end])
        room = max(4 * (b - a), len(r["data"]) // 12, 20)
        s = s.loc[r["data"].index[max(0, a - room)]:r["data"].index[min(len(r["data"]) - 1, b + room)]]
    s = _thin(s)
    fig, ax = _axes(1.9)
    if isinstance(s.index, pd.DatetimeIndex):
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.plot(s.index, s, "o" if r["batches"] else "-", ms=3, color=BLUE, lw=1.2)
    if start is not None:
        ax.axvspan(start, end, color=RED, alpha=0.12, lw=0)
    ax.set_ylabel(nice(name).replace("$", r"\$"), fontsize=9)
    return _picture(fig)


CSS = """
body{font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;color:#1d1d1d;background:#fff;max-width:860px;
margin:0 auto;padding:28px 20px 60px}h1{font-size:30px;line-height:1.15;margin:0 0 6px}h2{font-size:21px;margin:34px 0 8px}
h3{font-size:17px;margin:22px 0 4px}p{margin:6px 0 10px}.muted{color:#666;font-size:14px}.key{background:#eef5fd;padding:14px 18px;
border-radius:8px}img{width:100%;height:auto}li{margin:4px 0}@media print{h3,img{break-inside:avoid}body{padding:0}}
"""


def _reason_text(x):
    e = html.escape
    way = "higher" if x["up"] else "lower"
    text = f"<b>{e(nice(x['sensor']))}</b> was {way} than usual: {num(x['value'])}, usually about {num(x['usual'])}."
    return text + (" " + e(x["hint"]) if x["hint"] else "")


def headline(r):
    share = 100 * r["bad"] / r["labs"]
    q = nice(r["quality"])
    if not r["limits_given"]:
        return f"No limits were given, so this report looks at the most unusual 10% of {q} results."
    if not r["bad"]:
        return f"All {r['labs']:,} {q} results were within the limits."
    n = len(r["events"])
    return (f"{r['bad']:,} of {r['labs']:,} {q} results ({share:.1f}%) were outside the limits, "
            f"in {n} separate {'group' if r['batches'] else 'period'}{'' if n == 1 else 's'}.")


def build(r, title="Plant data report", source=""):
    """The report as a list of (kind, content) blocks. Text is already escaped; only <b> is used.

    The web page and the PDF are both made from this list, so they always say the same thing.
    """
    e, d = html.escape, r["data"]
    chart, big = _quality_chart(r)
    word = "group" if r["batches"] else "period"
    key = [e(headline(r))]
    if big:
        w = max(big, key=lambda x: x["by"])
        first = f" The strongest link was with <b>{e(nice(w['reasons'][0]['sensor']))}</b>." if w["reasons"] else ""
        key.append(f"The worst {word} was {e(span(w['start'], w['end']))}, when it reached {num(w['worst'])}.{first}")
    if r["moves"]:
        names = list(dict.fromkeys(nice(m["sensor"]) for m in r["moves"]))
        key.append(f"Sensors that behaved unusually: {e(', '.join(names))}.")
    shaded = "outside the limits" if r["limits_given"] else "outside the usual range"
    out = [("h1", e(title)),
           ("small", f"{e(source)} {len(d):,} rows, {e(span(d.index[0], d.index[-1]))}. {len(r['sensors'])} sensors."),
           ("key", key),
           ("h2", "Quality of each batch" if r["batches"] else "Quality over time"), ("chart", chart),
           ("small", f"Red shading marks results {shaded}. The numbers match the {word}s below.")]
    m = r["model"]
    out.append(("p", f"The blue line is an estimate of quality made only from the sensors. To check it, the computer learned "
                     f"from the first 70% of results and was tested on the last {m['tested']:,}. Its typical error was "
                     f"{num(m['error'])}. Always guessing the average would give {num(m['plain'])}."
                if m else e(r["why_no_model"])))
    if big:
        out.append(("h2", "What happened"))
        if len(r["events"]) > len(big):
            out.append(("small", f"The {len(big)} largest of {len(r['events'])} {word}s, in order."))
        for k, ev in enumerate(big, 1):
            side = "low" if ev["below"] else "high"
            out += [("h3", f"{k}. {e(span(ev['start'], ev['end']))}"),
                    ("p", f"Quality went too {side}. It reached {num(ev['worst'])}, {num(ev['by'])} past the limit, over "
                          f"{ev['results']:,} {'result' if ev['results'] == 1 else 'results'}.")]
            if ev["reasons"]:
                out += [("lead", "What was different at the time:"), ("list", [_reason_text(x) for x in ev["reasons"]]),
                        ("chart", _sensor_chart(r, ev["reasons"][0]["sensor"], ev["start"], ev["end"]))]
            else:
                out.append(("p", "No sensor in this file clearly explains it. The cause may be something that was not "
                                 "measured, such as the raw material."))
    if r["batches"]:
        out.append(("small", "Each row is a separate batch, so sensors were not checked for drifting over time."))
    else:
        out.append(("h2", "Sensors that behaved unusually"))
        if not r["moves"]:
            out.append(("p", "None. Every sensor stayed close to its own recent level."))
        elif r["moves_found"] > len(r["moves"]):
            out.append(("small", f"The {len(r['moves'])} clearest of {r['moves_found']}."))
    for x in r["moves"]:
        if x["kind"] == "stuck":
            text = f"The reading stayed at exactly {num(x['value'])}. The sensor or its connection may have failed."
        else:
            text = f"It went {'up' if x['up'] else 'down'} to {num(x['value'])} from about {num(x['usual'])}. {x['hint'] or ''}"
        out += [("h3", f"{e(nice(x['sensor']))}, {e(span(x['start'], x['end']))}"), ("p", e(text)),
                ("chart", _sensor_chart(r, x["sensor"], x["start"], x["end"]))]
    out += [("h2", "Problems in the data"),
            ("list", [e(n) for n in r["notes"]]) if r["notes"] else ("p", "None found."),
            ("h2", "How far to trust this"),
            ("p", "The report shows what changed at the same time as quality. Two things changing together does not prove that "
                  "one caused the other. Someone who knows the line should confirm a cause before acting on it.")]
    return out


def to_html(blocks):
    def one(kind, c):
        if kind == "chart":
            return f"<img alt='Chart' src='data:image/svg+xml;base64,{base64.b64encode(c['svg']).decode()}'>"
        if kind == "key":
            return "<div class=key><h2 style='margin-top:0'>In short</h2>" + "".join(f"<p>{t}</p>" for t in c) + "</div>"
        if kind == "list":
            return "<ul>" + "".join(f"<li>{t}</li>" for t in c) + "</ul>"
        if kind == "lead":
            return f"<p>{c}</p>"
        if kind == "small":
            return f"<p class=muted>{c}</p>"
        return f"<{kind}>{c}</{kind}>"
    title = next(c for k, c in blocks if k == "h1")
    return ("<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'>"
            f"<title>{title}</title><style>{CSS}</style>" + "".join(one(*b) for b in blocks) + "</html>")


def to_pdf(blocks):
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"      # covers accents and symbols
    pdfmetrics.registerFont(TTFont("Body", fonts / "DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("Body-Bold", fonts / "DejaVuSans-Bold.ttf"))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body", boldItalic="Body-Bold")

    def style(size, bold=False, before=0, after=5, color="#1d1d1d", **k):
        return ParagraphStyle(str(size), fontName="Body-Bold" if bold else "Body", fontSize=size, leading=size * 1.45,
                              spaceBefore=before, spaceAfter=after, textColor=color, splitLongWords=1, **k)
    styles = {"h1": style(20, True, after=4), "h2": style(13.5, True, 14), "h3": style(10.5, True, 9, 3, keepWithNext=1),
              "p": style(9.2), "small": style(8, color="#666666")}
    styles["lead"] = ParagraphStyle("lead", parent=styles["p"], keepWithNext=1)
    styles["h2"].keepWithNext = 1
    width = A4[0] - 40 * mm

    def one(kind, c):
        if kind == "chart":
            image = Image(io.BytesIO(c["png"]))
            image.drawHeight, image.drawWidth = image.imageHeight * width / image.imageWidth, width
            return image
        if kind == "list":
            return ListFlowable([ListItem(Paragraph(t, styles["p"])) for t in c], bulletType="bullet", start="•",
                                bulletFontName="Body", bulletFontSize=9, leftIndent=12)
        if kind == "key":
            cell = [Paragraph("In short", styles["h2"]), *(Paragraph(t, styles["p"]) for t in c)]
            return Table([[cell]], colWidths=[width], style=[("BACKGROUND", (0, 0), (-1, -1), "#eef5fd"),
                                                            ("BOX", (0, 0), (-1, -1), 0, "#eef5fd"),
                                                            ("LEFTPADDING", (0, 0), (-1, -1), 10)])
        return Paragraph(c, styles[kind])

    def footer(canvas, doc):
        canvas.setFont("Body", 7.5)
        canvas.setFillColor("#666666")
        canvas.drawRightString(A4[0] - 20 * mm, 11 * mm, f"Page {doc.page}")

    buf = io.BytesIO()
    title = html.unescape(next(c for k, c in blocks if k == "h1"))
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                            bottomMargin=18 * mm, title=title)
    doc.build([one(*b) for b in blocks], onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def summary(r):
    """The few numbers kept with a saved report, used on the home page and to compare reports."""
    d, lab = r["data"], r["data"][r["quality"]].dropna()
    links = [x["sensor"] for e in r["events"] for x in e["reasons"][:1]]
    return dict(quality=str(r["quality"]), headline=headline(r), covers=span(d.index[0], d.index[-1]), results=r["labs"],
                outside=r["bad"], outside_pct=100 * r["bad"] / r["labs"], average=float(lab.mean()),
                lowest=float(lab.min()), highest=float(lab.max()), spread=float(lab.std()), periods=len(r["events"]),
                low=r["low"], high=r["high"], limits_given=r["limits_given"],
                main_link=str(max(set(links), key=links.count)) if links else None,
                unusual_sensors=sorted({str(m["sensor"]) for m in r["moves"]}))


def compare(a, b):
    """Plain sentences on how report `b` differs from the earlier report `a`."""
    if a["quality"] != b["quality"]:
        return ["These reports measure different things, so their numbers cannot be compared."]
    out = []
    q = nice(a["quality"])
    if not (a["limits_given"] and b["limits_given"]):
        out.append("At least one report had no limits set, so the share outside the limits cannot be compared.")
    elif (a["low"], a["high"]) != (b["low"], b["high"]):
        out.append("The two reports used different limits, so the share outside the limits cannot be compared.")
    else:
        change = b["outside_pct"] - a["outside_pct"]
        if abs(change) < 0.05:
            out.append(f"The share outside the limits stayed at {b['outside_pct']:.1f}%.")
        else:
            out.append(f"The share outside the limits {'rose' if change > 0 else 'fell'} from {a['outside_pct']:.1f}% "
                       f"to {b['outside_pct']:.1f}%. That is {'worse' if change > 0 else 'better'}.")
    if num(a["average"]) == num(b["average"]):
        out.append(f"Average {q} stayed at {num(b['average'])}.")
    else:
        out.append(f"Average {q} went from {num(a['average'])} to {num(b['average'])}.")
    if abs(b["spread"] - a["spread"]) <= 0.05 * a["spread"]:
        out.append("Results were about as steady as before.")
    else:
        out.append(f"Results were {'steadier' if b['spread'] < a['spread'] else 'less steady'}: the typical spread went from "
                   f"{num(a['spread'])} to {num(b['spread'])}.")
    if b["main_link"] and a["main_link"]:
        same = a["main_link"] == b["main_link"]
        out.append(f"The strongest link was with {nice(b['main_link'])}" + (" both times." if same else
                   f", and with {nice(a['main_link'])} before."))
    if min(a["results"], b["results"]) < 30:
        out.append("One report has fewer than 30 results, so small differences may be chance.")
    return out
