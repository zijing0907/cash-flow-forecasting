"""Cash flow dashboard.

    streamlit run dashboard/app.py

Reads the tables written by `python run_pipeline.py`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cashflow import viz  # noqa: E402
from cashflow.config import ENTITY_LABEL, OUTPUTS, PROCESSED  # noqa: E402
from cashflow.viz import usd  # noqa: E402

st.set_page_config(page_title="Cash flow monitor", layout="wide")
CHART = {"displayModeBar": False}
ALL = "All entities"
PAGES = ["Overview", "Cash drivers", "Forecast", "Unusual activity", "Data & method"]
GOOD, BAD = "#006c10", "#dc3c3d"  # delta text colours, always paired with an arrow

st.markdown(
    """
<style>
/* page plane and white cards */
[data-testid="stAppViewContainer"], [data-testid="stMain"] {background: #f4f6fa;}
[data-testid="stHeader"] {background: transparent;}
.stAppDeployButton {display: none;}
[data-testid="stVerticalBlockBorderWrapper"] {background: #ffffff; border-radius: 10px;}
[data-testid="stMainBlockContainer"] {padding-top: 2.2rem;}

/* blue sidebar with a menu-style page list */
[data-testid="stSidebar"] {background: linear-gradient(180deg, #0f4a96 0%, #0e3d7e 100%);}
[data-testid="stSidebar"] * {color: #ffffff;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {color: rgba(255,255,255,0.72);}
[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,0.18);}
[data-testid="stSidebar"] [role="radiogroup"] {gap: 2px;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding: 9px 12px; border-radius: 8px; width: 100%; margin: 0; cursor: pointer;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background: rgba(255,255,255,0.08);}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked),
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {background: rgba(255,255,255,0.18);}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {font-weight: 600;}
/* hide the radio circle so the page list reads as a menu */
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {display: none;}
.brand {font-size: 22px; font-weight: 700; line-height: 1.2;}
.brand-sub {font-size: 13px; opacity: 0.72; margin-bottom: 6px;}

/* stat tiles */
.tile {padding: 14px 16px 12px; border: 1px solid rgba(11,11,11,0.08); border-radius: 10px; background: #fff; height: 100%;
       box-shadow: 0 1px 2px rgba(11,11,11,0.04);}
.tile-label {color: #666666; font-size: 13px;}
.tile-value {color: #191919; font-size: clamp(18px, 1.7vw, 26px); font-weight: 600; line-height: 1.3; white-space: nowrap;}
.tile-delta {font-size: 12px; color: #666666; min-height: 1.3em;}
.tile-delta b {font-weight: 600;}
.tile-note {color: #666666; font-size: 12px; min-height: 1.2em;}
.tile svg {display: block; margin-top: 6px;}
</style>
""",
    unsafe_allow_html=True,
)


def sparkline(values) -> str:
    """Small trend line: grey history, blue dot on the latest value."""
    v = [float(x) for x in values]
    if len(v) < 2:
        return ""
    w, h, pad = 120, 28, 3
    lo, hi = min(v), max(v)
    span = (hi - lo) or 1.0
    pts = [(pad + i * (w - 2 * pad) / (len(v) - 1), h - pad - (y - lo) / span * (h - 2 * pad)) for i, y in enumerate(v)]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    x, y = pts[-1]
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-hidden="true">'
            f'<polyline points="{path}" fill="none" stroke="#c2c2c2" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{viz.BLUE}" stroke="#fff" stroke-width="1.5"/></svg>')


def delta(change, label, up_is_good=True, pct=False) -> str:
    """Signed change with an arrow; green when the direction is good, red when it isn't."""
    if change is None or (isinstance(change, float) and np.isnan(change)):
        return f"<span>{label}</span>"
    up = change > 0
    colour = GOOD if up == up_is_good else BAD
    arrow = "▲" if up else ("▼" if change < 0 else "■")
    text = f"{abs(change):.1%}" if pct else usd(abs(change))
    return f'<b style="color:{colour}">{arrow} {text}</b> {label}'


def tiles(items):
    """Stat tiles. Each item: dict(label, value, delta=None, note=None, spark=None)."""
    for col, it in zip(st.columns(len(items)), items):
        col.markdown(
            f'<div class="tile"><div class="tile-label">{it["label"]}</div>'
            f'<div class="tile-value">{it["value"]}</div>'
            f'<div class="tile-delta">{it.get("delta") or "&nbsp;"}</div>'
            f'<div class="tile-note">{it.get("note") or "&nbsp;"}</div>{it.get("spark") or ""}</div>',
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------ data


@st.cache_data
def load():
    if not (OUTPUTS / "run_info.json").exists():
        return None
    d = {
        "tx": pd.read_parquet(PROCESSED / "transactions.parquet"),
        "opening": pd.read_csv(PROCESSED / "opening_balances.csv"),
        "scores": pd.read_csv(OUTPUTS / "model_scores.csv"),
        "long": pd.read_parquet(OUTPUTS / "backtest_6m.parquet"),
        "fwd": pd.read_parquet(OUTPUTS / "forecast_forward.parquet"),
        "bands": pd.read_parquet(OUTPUTS / "forecast_bands.parquet"),
        "flag_tx": pd.read_csv(OUTPUTS / "flagged_transactions.csv", parse_dates=["date"]),
        "flag_wk": pd.read_csv(OUTPUTS / "flagged_weeks.csv", parse_dates=["week"]),
        "weeks": pd.read_parquet(OUTPUTS / "weekly_errors.parquet"),
        "dq": pd.read_csv(OUTPUTS / "data_quality.csv"),
        "scen": pd.read_parquet(OUTPUTS / "scenario_netting.parquet"),
        "info": json.loads((OUTPUTS / "run_info.json").read_text()),
    }
    d["tx"]["display_group"] = d["tx"]["category_group"].map(viz.DISPLAY_GROUP)
    for k in ("long", "fwd"):
        d[k]["display_group"] = d[k]["category_group"].map(viz.DISPLAY_GROUP)
    return d


D = load()
if D is None:
    st.error("No results yet. Run `python run_pipeline.py` first, then reload this page.")
    st.stop()

info = D["info"]
best = info["best_model"]
data_end = pd.Timestamp(info["data_end"])
MONTHS = list(pd.date_range(pd.Timestamp(info["data_start"]).to_period("M").to_timestamp(), data_end, freq="MS"))

# ------------------------------------------------------------------ sidebar: brand and pages

with st.sidebar:
    st.markdown('<div class="brand">Cash flow monitor</div>'
                '<div class="brand-sub">8 entities · Asia-Pacific · USD</div>', unsafe_allow_html=True)
    page = st.radio("Page", PAGES, label_visibility="collapsed")
    st.divider()
    hide_text = st.toggle(
        "Hide payer/payee text",
        value=True,
        help="Header text can contain customer names. Keep this on for screenshots.",
    )
    st.caption(
        f"Data: {pd.Timestamp(info['data_start']):%d %b} – {data_end:%d %b %Y}. Amounts in USD at a fixed rate "
        "per entity."
    )

# ------------------------------------------------------------------ filter bar

st.title(page)
with st.container(border=True):
    f_ent, f_months, f_export = st.columns([2, 4, 1.2], vertical_alignment="bottom")
    entity = f_ent.selectbox(
        "Entity", [ALL] + sorted(D["tx"]["entity"].unique()), format_func=lambda e: ENTITY_LABEL.get(e, e)
    )
    m0, m1 = f_months.select_slider(
        "Months",
        options=MONTHS,
        value=(MONTHS[0], MONTHS[-1]),
        format_func=lambda m: f"{m:%b %Y}",
        disabled=page in ("Forecast", "Data & method"),
        help="Not used on the Forecast page, which always starts after the last actual day.",
    )
    export_slot = f_export.empty()


def pick(df, col="entity"):
    return df if entity == ALL else df[df[col] == entity]


def export(df: pd.DataFrame, name: str, what: str):
    export_slot.download_button(
        "Export CSV", df.to_csv(index=False).encode(), f"{name}.csv", "text/csv", help=f"Downloads {what}.",
        width="stretch",
    )


d0 = m0
d1 = min(m1 + pd.offsets.MonthEnd(0), data_end)
RANGE = f"{m1:%b %Y}" if m0 == m1 else f"{m0:%b}–{m1:%b %Y}" if m0.year == m1.year else f"{m0:%b %Y}–{m1:%b %Y}"

tx_ent = pick(D["tx"])  # whole period, chosen entity
opening_ent = float(pick(D["opening"])["opening_usd"].sum())
start_bal = opening_ent + tx_ent.loc[tx_ent["date"] < d0, "amount_usd"].sum()
tx = tx_ent[(tx_ent["date"] >= d0) & (tx_ent["date"] <= d1)]


def weekly_actual(t: pd.DataFrame, start: float, end: pd.Timestamp) -> pd.DataFrame:
    w = t.groupby("week")["amount_usd"].agg(
        inflow=lambda s: s[s > 0].sum(), outflow=lambda s: s[s < 0].sum(), net="sum"
    )
    w["balance"] = start + w["net"].cumsum()
    w["week_end"] = (w.index + pd.Timedelta(days=6)).where(w.index + pd.Timedelta(days=6) <= end, end)
    return w.reset_index()


def monthly(t: pd.DataFrame, start: float) -> pd.DataFrame:
    m = t.groupby("month")["amount_usd"].agg(
        inflow=lambda s: s[s > 0].sum(), outflow=lambda s: -s[s < 0].sum(), net="sum"
    ).reindex(MONTHS, fill_value=0.0)
    m["balance"] = start + m["net"].cumsum()
    return m


wk = weekly_actual(tx, start_bal, d1)
st.caption(f"{ENTITY_LABEL.get(entity, entity)} · {RANGE if page not in ('Forecast', 'Data & method') else 'full period'}")

# ------------------------------------------------------------------ overview

if page == "Overview":
    mon = monthly(tx_ent, opening_ent)
    sel = mon.loc[m0:m1]
    cur = mon.loc[m1]
    prev = mon.loc[m1 - pd.offsets.MonthBegin(1)] if m1 > MONTHS[0] else None
    vs = f"vs {(m1 - pd.offsets.MonthBegin(1)):%b}" if prev is not None else "no earlier month"
    pct = lambda a, b: (a - b) / abs(b) if prev is not None and b else None  # noqa: E731
    low = wk.loc[wk["balance"].idxmin()]
    many = len(sel) > 1
    tiles([
        dict(label=f"Cash in · {m1:%b %Y}", value=usd(cur["inflow"]),
             delta=delta(pct(cur["inflow"], prev["inflow"]) if prev is not None else None, vs, True, pct=True),
             note=f"{RANGE}: {usd(sel['inflow'].sum())}" if many else None, spark=sparkline(sel["inflow"])),
        dict(label=f"Cash out · {m1:%b %Y}", value=usd(cur["outflow"]),
             delta=delta(pct(cur["outflow"], prev["outflow"]) if prev is not None else None, vs, False, pct=True),
             note=f"{RANGE}: {usd(sel['outflow'].sum())}" if many else None, spark=sparkline(sel["outflow"])),
        dict(label=f"Net cash · {m1:%b %Y}", value=usd(cur["net"]),
             delta=delta(cur["net"] - prev["net"] if prev is not None else None, vs, True),
             note=f"{RANGE}: {usd(sel['net'].sum())}" if many else None, spark=sparkline(sel["net"])),
        dict(label=f"Cash on {d1:%d %b %Y}", value=usd(cur["balance"]),
             delta=delta(cur["balance"] - prev["balance"] if prev is not None else None, f"vs end of {(m1 - pd.offsets.MonthBegin(1)):%b}" if prev is not None else vs, True),
             note=f"{usd(start_bal)} on {d0:%d %b}", spark=sparkline(sel["balance"])),
        dict(label="Lowest week-end cash", value=usd(low["balance"]), note=f"week of {low['week']:%d %b %Y}"),
    ])
    st.write("")

    with st.container(border=True):
        st.subheader("Cash in and out each week")
        fig = go.Figure()
        fig.add_bar(x=wk["week"], y=wk["inflow"], name="Cash in", marker_color=viz.INFLOW, marker_cornerradius=4,
                    hovertemplate="%{y:$,.3s}<extra>Cash in</extra>")
        fig.add_bar(x=wk["week"], y=wk["outflow"], name="Cash out", marker_color=viz.OUTFLOW, marker_cornerradius=4,
                    hovertemplate="%{y:$,.3s}<extra>Cash out</extra>")
        fig.add_scatter(x=wk["week"], y=wk["net"], name="Net cash", mode="lines+markers",
                        line=dict(color=viz.INK, width=2), marker=dict(size=7, color=viz.INK, line=dict(color="white", width=2)),
                        hovertemplate="%{y:$,.3s}<extra>Net</extra>")
        fig.update_layout(barmode="relative", hovermode="x unified")
        st.plotly_chart(viz.style(fig, 340), width="stretch", config=CHART)
        if entity == ALL:
            st.caption("Big payments go out in the second half of each month and customer receipts arrive in the last "
                       "days, so net cash swings from a deep negative week to a strong positive one every month.")

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Week-end cash balance")
        fig = go.Figure()
        fig.add_scatter(x=wk["week_end"], y=wk["balance"], mode="lines", line=dict(color=viz.BLUE, width=2),
                        fill="tozeroy", fillcolor=viz.BAND, hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra></extra>")
        st.plotly_chart(viz.style(fig, 300, legend=False), width="stretch", config=CHART)

    with right, st.container(border=True):
        st.subheader("Inside an average month")
        t = tx.assign(day=tx["date"].dt.day, mon=tx["month"])
        daily = t.groupby(["mon", "day"])["amount_usd"].sum().unstack(fill_value=0.0).reindex(columns=range(1, 32), fill_value=0.0)
        cum = daily.cumsum(axis=1)
        avg = cum.mean()
        lo, hi = cum.quantile(0.1), cum.quantile(0.9)
        fig = go.Figure()
        fig.add_scatter(x=list(avg.index) + list(avg.index[::-1]), y=list(hi) + list(lo[::-1]), fill="toself",
                        fillcolor=viz.BAND, line=dict(width=0), hoverinfo="skip", name="Range of months (P10–P90)")
        fig.add_scatter(x=avg.index, y=avg, mode="lines", line=dict(color=viz.BLUE, width=2), name="Average month",
                        hovertemplate="Day %{x}: %{y:$,.3s}<extra>Average</extra>")
        dmin = int(avg.idxmin())
        fig.add_scatter(x=[dmin], y=[avg.min()], mode="markers+text", marker=dict(size=9, color=viz.BLUE, line=dict(color="white", width=2)),
                        text=[f"Day {dmin}: {usd(avg.min())}"], textposition="bottom center", textfont=dict(color=viz.INK),
                        showlegend=False, hoverinfo="skip")
        fig.update_xaxes(title="Day of month", dtick=5)
        st.plotly_chart(viz.style(fig, 300), width="stretch", config=CHART)
    st.caption(f"Running net cash from the 1st of the month, averaged over {RANGE}. For this selection it bottoms out on "
               f"day {dmin}." + (" Across the group that is right after intercompany netting (24th–26th): the "
                                 "business pays the group before its customers pay it at month end." if entity == ALL else ""))

    with st.expander("Table: month by month"):
        mt = sel.copy()
        mt["inflow_mom"] = mon["inflow"].pct_change().loc[m0:m1]
        mt["outflow_mom"] = mon["outflow"].pct_change().loc[m0:m1]
        mt = mt.reset_index(names="month").assign(month=lambda d: d["month"].dt.strftime("%b %Y"))
        st.dataframe(
            mt[["month", "inflow", "inflow_mom", "outflow", "outflow_mom", "net", "balance"]],
            hide_index=True, width="stretch",
            column_config={
                "month": "Month",
                "inflow": st.column_config.NumberColumn("Cash in (USD)", format="%,.0f"),
                "inflow_mom": st.column_config.NumberColumn("Cash in vs previous month", format="percent"),
                "outflow": st.column_config.NumberColumn("Cash out (USD)", format="%,.0f"),
                "outflow_mom": st.column_config.NumberColumn("Cash out vs previous month", format="percent"),
                "net": st.column_config.NumberColumn("Net (USD)", format="%,.0f"),
                "balance": st.column_config.NumberColumn("Month-end cash (USD)", format="%,.0f"),
            },
        )
    with st.expander("Table: weekly cash in, out and balance"):
        st.dataframe(
            wk.assign(week=wk["week"].dt.date)[["week", "inflow", "outflow", "net", "balance"]],
            hide_index=True, width="stretch",
            column_config={"week": "Week starting"} | {
                k: st.column_config.NumberColumn(label, format="%,.0f")
                for k, label in [("inflow", "Cash in (USD)"), ("outflow", "Cash out (USD)"), ("net", "Net (USD)"),
                                 ("balance", "Week-end cash (USD)")]
            },
        )

# ------------------------------------------------------------------ drivers

elif page == "Cash drivers":
    with st.container(border=True):
        st.subheader("Where cash came from and went, by month")
        m = tx.groupby(["month", "display_group", "direction"])["amount_usd"].sum().reset_index()
        fig = go.Figure()
        shown = set()
        for direction, order in (("Inflow", viz.INFLOW_STACK), ("Outflow", viz.OUTFLOW_STACK)):
            for g in order:
                s = m[(m["display_group"] == g) & (m["direction"] == direction)]
                if s.empty or s["amount_usd"].abs().sum() < 1:
                    continue
                fig.add_bar(x=s["month"], y=s["amount_usd"], name=g, legendgroup=g, showlegend=g not in shown,
                            marker=dict(color=viz.GROUP_COLOR[g], line=dict(color="white", width=1)),
                            hovertemplate=f"{g}: " + "%{y:$,.3s}<extra></extra>")
                shown.add(g)
        fig.update_layout(barmode="relative", bargap=0.45, hovermode="x unified")
        fig.update_xaxes(dtick="M1", tickformat="%b")
        st.plotly_chart(viz.style(fig, 420), width="stretch", config=CHART)

    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        st.subheader(f"From opening to closing cash, {RANGE}")
        totals = tx.groupby("display_group")["amount_usd"].sum()
        order = list(dict.fromkeys(g for g in viz.INFLOW_STACK + viz.OUTFLOW_STACK if g in totals.index))
        order = sorted(order, key=lambda g: -totals[g])
        closing = start_bal + totals.sum()
        fig = go.Figure(go.Waterfall(
            x=[f"Cash {d0:%d %b}"] + order + [f"Cash {d1:%d %b}"],
            y=[start_bal] + [totals[g] for g in order] + [closing],
            measure=["absolute"] + ["relative"] * len(order) + ["total"],
            increasing=dict(marker=dict(color=viz.INFLOW)),
            decreasing=dict(marker=dict(color=viz.OUTFLOW)),
            totals=dict(marker=dict(color="#3f4444")),
            connector=dict(line=dict(color=viz.AXIS, width=1)),
            text=[usd(start_bal)] + [usd(totals[g]) for g in order] + [usd(closing)],
            textposition="outside", textfont=dict(color=viz.INK, size=11),
            hovertemplate="%{x}: %{text}<extra></extra>",
        ))
        fig.update_xaxes(tickangle=-30)
        st.plotly_chart(viz.style(fig, 440, legend=False), width="stretch", config=CHART)

    with right, st.container(border=True):
        st.subheader("Share of all cash out")
        out = tx[tx["amount_usd"] < 0].groupby("display_group")["amount_usd"].sum().abs()
        share = (out / out.sum()).sort_values()
        fig = go.Figure(go.Bar(
            y=share.index, x=share.values, orientation="h", marker_color=viz.OUTFLOW, marker_cornerradius=4,
            text=[f"{v:.0%}" for v in share.values], textposition="outside", textfont=dict(color=viz.INK),
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        ))
        fig.update_layout(bargap=0.4)
        fig = viz.style(fig, 440, legend=False, ytickformat="")
        fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=viz.GRID, range=[0, share.max() * 1.3])
        fig.update_traces(cliponaxis=False)
        fig.update_yaxes(showgrid=False, zeroline=False)
        st.plotly_chart(fig, width="stretch", config=CHART)

    with st.container(border=True):
        st.subheader("When in the month each type of cash moves")
        t = tx.assign(day=tx["date"].dt.day)
        heat = t.groupby(["display_group", "day"])["amount_usd"].sum().abs().unstack(fill_value=0.0).reindex(columns=range(1, 32), fill_value=0.0)
        heat = heat.div(heat.sum(axis=1), axis=0)
        rows = [g for g in viz.INFLOW_STACK + viz.OUTFLOW_STACK if g in heat.index]
        heat = heat.loc[list(dict.fromkeys(rows))]
        fig = go.Figure(go.Heatmap(
            z=heat.values, x=heat.columns, y=heat.index, xgap=2, ygap=2,
            colorscale=[[0, "#f4f8fe"], [0.15, "#b6d5f8"], [0.4, "#519ced"], [0.7, "#1b64be"], [1, "#0e3d7e"]],
            colorbar=dict(title=dict(text="Share", font=dict(color=viz.INK_2)), tickformat=".0%", thickness=10, outlinewidth=0,
                          tickfont=dict(color=viz.INK_2)),
            hovertemplate="%{y}, day %{x}: %{z:.1%} of its total in the period<extra></extra>",
        ))
        fig = viz.style(fig, 360, legend=False, ytickformat="")
        fig.update_xaxes(dtick=1, title="Day of month")
        fig.update_yaxes(zeroline=False, gridcolor="rgba(0,0,0,0)", autorange="reversed")
        st.plotly_chart(fig, width="stretch", config=CHART)
        st.caption("Each row adds up to 100%. Across the group, intercompany netting is mostly paid on the 24th–26th, "
                   "customer receipts mostly land on the 27th–31st, and payroll mostly goes out on the 20th–27th.")

    with st.container(border=True):
        st.subheader("What if intercompany netting were paid at month end?")
        sc = pick(D["scen"]).groupby("date")[["actual", "scenario"]].sum().loc[d0:d1]
        fig = go.Figure()
        fig.add_scatter(x=sc.index, y=sc["actual"], name="Actual", mode="lines", line=dict(color=viz.INK, width=2),
                        hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>Actual</extra>")
        fig.add_scatter(x=sc.index, y=sc["scenario"], name="Netting paid on the last day of the month", mode="lines",
                        line=dict(color=viz.BLUE, width=2), hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>What-if</extra>")
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(viz.style(fig, 340), width="stretch", config=CHART)
        st.caption(
            f"Daily cash with every intercompany netting payment moved to the last day of its month, after most "
            f"customer receipts. Lowest day: {usd(sc['actual'].min())} actual vs {usd(sc['scenario'].min())} in the "
            f"what-if. Days below zero: {int((sc['actual'] < 0).sum())} vs {int((sc['scenario'] < 0).sum())}."
        )

    if entity == ALL:
        with st.container(border=True):
            st.subheader("Each entity's week-end cash")
            ents = sorted(D["tx"]["entity"].unique())
            opening_by = D["opening"].set_index("entity")["opening_usd"]
            fig = make_subplots(rows=2, cols=4, shared_xaxes=True, subplot_titles=[ENTITY_LABEL[e] for e in ents],
                                vertical_spacing=0.16, horizontal_spacing=0.06)
            for i, e in enumerate(ents):
                te = D["tx"][D["tx"]["entity"] == e]
                w = (te.groupby("week")["amount_usd"].sum().cumsum() + float(opening_by[e]))
                w = w[(w.index >= d0 - pd.Timedelta(days=6)) & (w.index <= d1)]
                r, cidx = divmod(i, 4)
                fig.add_scatter(x=w.index, y=w.values, mode="lines", line=dict(color=viz.BLUE, width=2), showlegend=False,
                                hovertemplate=f"{e} " + "%{x|%d %b}: %{y:$,.3s}<extra></extra>", row=r + 1, col=cidx + 1)
            fig = viz.style(fig, 460, legend=False)
            fig.update_annotations(font=dict(color=viz.INK, size=12))
            fig.update_xaxes(tickformat="%b")
            st.plotly_chart(fig, width="stretch", config=CHART)
            scen = D["scen"][(D["scen"]["date"] >= d0) & (D["scen"]["date"] <= d1)]
            lows = {e: scen.loc[scen["entity"] == e, "actual"] for e in ents}
            dipped = [e for e, b in lows.items() if len(b) and b.min() < 0]
            ended = [e for e, b in lows.items() if len(b) and b.iloc[-1] < 0]
            st.caption(
                f"{len(dipped)} of {len(ents)} entities go below zero on at least one day"
                + (f" ({', '.join(dipped)})" if dipped else "")
                + (f", and {', '.join(ended)} end{'s' if len(ended) == 1 else ''} the period below zero" if ended else "")
                + ". A negative balance means the entity is relying on group funding or an overdraft."
            )

    with st.expander("Table: categories, how they were grouped, and their totals"):
        cat = tx.groupby(["category", "category_group", "display_group", "expected_direction", "activity"]).agg(
            rows=("amount_usd", "size"), total_usd=("amount_usd", "sum")).reset_index().sort_values("total_usd")
        st.dataframe(cat, hide_index=True, width="stretch",
                     column_config={"total_usd": st.column_config.NumberColumn("Total (USD)", format="%,.0f")})

# ------------------------------------------------------------------ forecast

elif page == "Forecast":
    wk_all = weekly_actual(tx_ent, opening_ent, data_end)
    bands = D["bands"][D["bands"]["entity"] == entity].sort_values("week").copy()
    bands["week_end"] = bands["week"] + pd.Timedelta(days=6)
    fwd = pick(D["fwd"])
    first_week = pd.Timestamp(info["forward_first_week"])
    next4 = [first_week + pd.Timedelta(weeks=i) for i in range(4)]

    fw = fwd.groupby(["week", "sign"])["forecast"].sum().unstack(fill_value=0.0)
    fw["net"] = fw.sum(axis=1)
    near = bands.set_index("week").loc[next4]
    low_row = bands.loc[bands["balance_p50"].idxmin()]
    end_row = bands.iloc[-1]

    tiles([
        dict(label="Expected net cash, next 4 weeks", value=usd(fw.loc[next4, "net"].sum()),
             note=f"{next4[0]:%d %b} – {next4[-1] + pd.Timedelta(days=6):%d %b %Y}"),
        dict(label=f"Cash on {next4[-1] + pd.Timedelta(days=6):%d %b}", value=usd(near["balance_p50"].iloc[-1]),
             note=f"likely {usd(near['balance_p10'].iloc[-1])} to {usd(near['balance_p90'].iloc[-1])}"),
        dict(label="Lowest week, next 6 months", value=usd(low_row["balance_p50"]),
             delta=f'<b style="color:{BAD if low_row["prob_negative"] >= 0.2 else viz.INK_2}">'
                   f'{"⚠ " if low_row["prob_negative"] >= 0.2 else ""}{low_row["prob_negative"]:.0%} chance below zero</b>',
             note=f"week of {low_row['week']:%d %b %Y}"),
        dict(label=f"Cash on {end_row['week_end']:%d %b %Y}", value=usd(end_row["balance_p50"]),
             note=f"likely {usd(end_row['balance_p10'])} to {usd(end_row['balance_p90'])}",
             spark=sparkline(bands["balance_p50"])),
    ])
    st.write("")

    with st.container(border=True):
        st.subheader("Week-end cash: actual and 6-month forecast")
        fig = go.Figure()
        x_band = [data_end] + list(bands["week_end"])
        last_bal = float(wk_all["balance"].iloc[-1])
        hi = [last_bal] + list(bands["balance_p90"])
        lo = [last_bal] + list(bands["balance_p10"])
        fig.add_scatter(x=x_band + x_band[::-1], y=hi + lo[::-1], fill="toself", fillcolor=viz.BAND, line=dict(width=0),
                        name="Likely range (P10–P90)", hoverinfo="skip")
        fig.add_scatter(x=wk_all["week_end"], y=wk_all["balance"], mode="lines", name="Actual", line=dict(color=viz.INK, width=2),
                        hovertemplate="%{x|%d %b %Y}: %{y:$,.3s}<extra>Actual</extra>")
        fig.add_scatter(x=x_band, y=[last_bal] + list(bands["balance_p50"]), mode="lines", name="Forecast",
                        line=dict(color=viz.BLUE, width=2),
                        customdata=np.c_[[np.nan] + list(bands["balance_p10"]), [np.nan] + list(bands["balance_p90"]),
                                         [np.nan] + list(bands["prob_negative"])],
                        hovertemplate="%{x|%d %b %Y}: %{y:$,.3s} (range %{customdata[0]:$,.3s} to %{customdata[1]:$,.3s}, "
                                      "%{customdata[2]:.0%} chance below zero)<extra>Forecast</extra>")
        fig.add_vline(x=data_end, line=dict(color=viz.AXIS, width=1))
        fig.add_annotation(x=data_end, y=1.0, yref="paper", text="Forecast starts", showarrow=False, xanchor="left",
                           yanchor="bottom", font=dict(color=viz.INK_2, size=12), xshift=4)
        st.plotly_chart(viz.style(fig, 420), width="stretch", config=CHART)
        risky = bands.nlargest(2, "prob_negative").sort_values("week")
        st.caption(
            "The dips are netting weeks, deepest in the first month of each quarter, when intercompany netting is "
            "larger. Highest risk of a negative balance: "
            + " and ".join(f"week of {r.week:%d %b %Y} ({r.prob_negative:.0%})" for r in risky.itertuples())
            + ". The range comes from re-sampling the model's own past 4-week errors."
        )

    tbl = pd.DataFrame({
        "Week starting": [w.date() for w in next4],
        "Cash in": fw.loc[next4, "in"].values if "in" in fw else 0.0,
        "Cash out": fw.loc[next4, "out"].values if "out" in fw else 0.0,
        "Net": fw.loc[next4, "net"].values,
        "Week-end cash": near["balance_p50"].values,
        "Low case (P10)": near["balance_p10"].values,
        "Chance below zero": near["prob_negative"].values,
    })
    with st.container(border=True):
        st.subheader("Next 4 weeks")
        money = {k: st.column_config.NumberColumn(k + " (USD)", format="%,.0f")
                 for k in ["Cash in", "Cash out", "Net", "Week-end cash", "Low case (P10)"]}
        st.dataframe(tbl, hide_index=True, width="stretch",
                     column_config=money | {"Chance below zero": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    with st.container(border=True):
        st.subheader("What drives the next 4 weeks")
        drv = fwd[fwd["week"].isin(next4)].groupby("display_group")["forecast"].sum()
        drv = drv[drv.abs() > 1].sort_values()
        fig = go.Figure(go.Bar(
            y=drv.index, x=drv.values, orientation="h", marker_cornerradius=4,
            marker_color=[viz.INFLOW if v > 0 else viz.OUTFLOW for v in drv.values],
            text=[usd(v) for v in drv.values], textposition="outside", textfont=dict(color=viz.INK),
            hovertemplate="%{y}: %{x:$,.3s}<extra></extra>",
        ))
        fig = viz.style(fig, 300, legend=False, ytickformat="")
        span = max(abs(drv.min()), abs(drv.max()))
        fig.update_xaxes(tickformat="$~s", showgrid=True, gridcolor=viz.GRID, zeroline=True, zerolinecolor=viz.AXIS,
                         range=[-span * 1.25 if drv.min() < 0 else 0, span * 1.25 if drv.max() > 0 else 0])
        fig.update_yaxes(showgrid=False, zeroline=False)
        fig.update_traces(cliponaxis=False)
        st.plotly_chart(fig, width="stretch", config=CHART)
        st.caption("Forecast cash in (blue) and out (orange) by type over the next 4 weeks."
                   + (" Customer receipts carry liquidity; intercompany netting and supplier payments are the main risk."
                      if entity == ALL else ""))

    with st.container(border=True):
        st.subheader("Does the model work? Forecast made on 5 May vs what happened")
        long = pick(D["long"])
        long = long[long["model"] == best]
        lw = long.groupby(["week", "sign"])[["forecast", "actual"]].sum().unstack(fill_value=0.0)
        lw_net = pd.DataFrame({"forecast": lw["forecast"].sum(axis=1), "actual": lw["actual"].sum(axis=1)})
        origin = pd.Timestamp(info["long_origin"])
        bal0 = opening_ent + tx_ent.loc[tx_ent["date"] < origin, "amount_usd"].sum()
        a, b = st.columns(2)
        with a:
            fig = go.Figure()
            xe = lw_net.index + pd.Timedelta(days=6)
            fig.add_scatter(x=xe, y=bal0 + lw_net["actual"].cumsum(), name="Actual", mode="lines", line=dict(color=viz.INK, width=2),
                            hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>Actual</extra>")
            fig.add_scatter(x=xe, y=bal0 + lw_net["forecast"].cumsum(), name="Forecast", mode="lines", line=dict(color=viz.BLUE, width=2),
                            hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>Forecast</extra>")
            st.markdown("**Week-end cash**")
            st.plotly_chart(viz.style(fig, 320), width="stretch", config=CHART)
        with b:
            fig = go.Figure()
            fig.add_scatter(x=lw_net.index, y=lw_net["actual"], name="Actual", mode="lines", line=dict(color=viz.INK, width=2),
                            hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>Actual</extra>")
            fig.add_scatter(x=lw_net.index, y=lw_net["forecast"], name="Forecast", mode="lines", line=dict(color=viz.BLUE, width=2),
                            hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>Forecast</extra>")
            fig.update_layout(hovermode="x unified")
            st.markdown("**Weekly net cash**")
            st.plotly_chart(viz.style(fig, 320), width="stretch", config=CHART)
        gap = (lw_net["forecast"] - lw_net["actual"]).cumsum()
        st.caption(f"Trained on January–April only. Over the next {info['long_weeks']} weeks the forecast balance was off by "
                   f"{usd(gap.abs().mean())} on average and finished {usd(abs(gap.iloc[-1]))} "
                   f"{'above' if gap.iloc[-1] > 0 else 'below'} the actual balance. It catches the monthly rhythm (the dips "
                   "line up), but exact receipt days still move by a week, so single weeks miss by more than the balance does.")

    with st.container(border=True):
        st.subheader("Accuracy of each method (all entities)")
        scores = D["scores"].copy()
        scores["model"] = np.where(scores["model"] == best, "★ " + scores["model"], scores["model"])
        st.dataframe(
            scores[["test", "model", "net_mae", "inflow_wape", "outflow_wape", "balance_mae", "balance_bias"]],
            hide_index=True, width="stretch",
            column_config={
                "test": "Test", "model": "Method",
                "net_mae": st.column_config.NumberColumn("Weekly net error, MAE (USD)", format="%,.0f"),
                "inflow_wape": st.column_config.NumberColumn("Cash-in error (WAPE)", format="percent"),
                "outflow_wape": st.column_config.NumberColumn("Cash-out error (WAPE)", format="percent"),
                "balance_mae": st.column_config.NumberColumn("Ending-balance error (USD)", format="%,.0f"),
                "balance_bias": st.column_config.NumberColumn("Ending-balance bias (USD)", format="%,.0f"),
            },
        )
        st.caption("Rolling test: a fresh 4-week forecast every Monday from 3 Mar to 29 Sep (31 forecasts); ending-balance "
                   "error is the average miss after 4 weeks. 6-month test: one forecast from 5 May; ending-balance error is "
                   "the miss after 25 weeks. MAPE is not used because weekly net cash crosses zero.")

    fc_export = bands[["week", "net_p50", "balance_p10", "balance_p50", "balance_p90", "prob_negative"]].copy()
    fc_export.insert(0, "entity", entity)
    export(fc_export, f"forecast_{entity.replace(' ', '_').lower()}", "the 26-week forecast with its likely range")

# ------------------------------------------------------------------ anomalies

elif page == "Unusual activity":
    ft = pick(D["flag_tx"])
    ft = ft[(ft["date"] >= d0) & (ft["date"] <= d1)]
    counts = ft["priority"].value_counts()
    dups = ft[ft["reasons"].str.contains("duplicate payment")]
    tiles([
        dict(label="High priority", value=f"{int(counts.get('High', 0))}", note="large or likely duplicate payments"),
        dict(label="Medium priority", value=f"{int(counts.get('Medium', 0))}", note="worth a look"),
        dict(label="Low priority", value=f"{int(counts.get('Low', 0))}", note="refunds, zero amounts, repeat receipts"),
        dict(label="Possible duplicate payments", value=f"{len(dups)} lines", note=f"{usd(-dups['amount_usd'].sum())} paid out"),
    ])
    st.write("")

    with st.container(border=True):
        st.subheader("Transactions to review")
        rules = sorted({r for rs in D["flag_tx"]["reasons"] for r in rs.split(" | ")})
        p1, p2 = st.columns([1, 3])
        pr = p1.multiselect("Priority", ["High", "Medium", "Low"], default=["High", "Medium"])
        rl = p2.multiselect("Reason", rules, default=rules)
        has_reason = ft["reasons"].map(lambda s: any(r in s for r in rl)).astype(bool)
        view = ft[ft["priority"].isin(pr) & has_reason]
        shown_cols = ["priority", "date", "entity", "category", "amount_usd", "amount_local", "currency", "reasons",
                      "doc_no", "header_text", "reference", "offset_account"]
        out = view[shown_cols].copy()
        if hide_text:
            out["header_text"] = "hidden"
        out["date"] = out["date"].dt.date
        st.dataframe(
            out, hide_index=True, width="stretch", height=420,
            column_config={
                "priority": "Priority", "date": "Date", "entity": "Entity", "category": "Category",
                "amount_usd": st.column_config.NumberColumn("Amount (USD)", format="%,.0f"),
                "amount_local": st.column_config.NumberColumn("Amount (local)", format="%,.0f"),
                "currency": "Ccy", "reasons": st.column_config.TextColumn("Why it was flagged", width="large"),
                "doc_no": st.column_config.NumberColumn("Document no.", format="%d"),
                "header_text": "Header text", "reference": "Bank reference", "offset_account": "Offsetting account",
            },
        )
        st.caption("Possible duplicates: same entity, category and exact amount within 3 days (payments of $1K+). "
                   "Unusually large: more than 3.5 robust standard deviations above the entity's other $1K+ payments "
                   "in that category. Low-priority items are mostly small refunds and zero-amount postings.")
    export(out, "transactions_to_review", f"the {len(out):,} transactions in this review list")

    with st.container(border=True):
        st.subheader("Weeks that broke the pattern")
        in_range = lambda d: d[(d["week"] >= d0 - pd.Timedelta(days=6)) & (d["week"] <= d1)]  # noqa: E731
        we = in_range(D["weeks"][D["weeks"]["entity"] == entity]).sort_values("week")
        fwk = in_range(D["flag_wk"][D["flag_wk"]["entity"] == entity])
        fig = go.Figure()
        fig.add_scatter(x=we["week"], y=we["actual"], name="Actual net cash", mode="lines", line=dict(color=viz.INK, width=2),
                        hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>Actual</extra>")
        fig.add_scatter(x=we["week"], y=we["forecast"], name="Expected (1 week ahead)", mode="lines", line=dict(color=viz.BLUE, width=2),
                        hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>Expected</extra>")
        if not fwk.empty:
            fig.add_scatter(x=fwk["week"], y=fwk["actual_net"], name="Flagged week", mode="markers",
                            marker=dict(size=12, color=viz.STATUS_SERIOUS, symbol="diamond", line=dict(color="white", width=2)),
                            customdata=np.c_[fwk["type"], fwk["main_driver"], fwk["error"]],
                            hovertemplate="%{x|%d %b}: %{customdata[0]}<br>Off by %{customdata[2]:$,.3s}, mainly %{customdata[1]}<extra>Flagged</extra>")
        fig.update_layout(hovermode="closest")
        st.plotly_chart(viz.style(fig, 340), width="stretch", config=CHART)
        if fwk.empty:
            st.info("No weeks flagged for this selection.")
        else:
            st.dataframe(
                fwk.assign(week=fwk["week"].dt.date)[["week", "expected_net", "actual_net", "error", "type", "main_driver", "driver_error"]],
                hide_index=True, width="stretch",
                column_config={
                    "week": "Week starting",
                    "expected_net": st.column_config.NumberColumn("Expected (USD)", format="%,.0f"),
                    "actual_net": st.column_config.NumberColumn("Actual (USD)", format="%,.0f"),
                    "error": st.column_config.NumberColumn("Difference (USD)", format="%,.0f"),
                    "type": "What it looks like", "main_driver": "Main driver",
                    "driver_error": st.column_config.NumberColumn("Main driver's part (USD)", format="%,.0f"),
                },
            )
        st.caption("A week is flagged when actual net cash differs from the 1-week-ahead forecast by more than 3.5 robust "
                   "standard deviations and at least $250K. 'Timing shift' means the next or previous week has an offsetting "
                   "miss: money arrived or left a week early or late, rather than being gained or lost. Covers Mar–Oct "
                   "(the first two months train the model).")

# ------------------------------------------------------------------ method

elif page == "Data & method":
    with st.container(border=True):
        st.subheader("Data checks and what was done about them")
        st.dataframe(D["dq"], hide_index=True, width="stretch",
                     column_config={"check": "Check", "rows": st.column_config.NumberColumn("Rows", format="%,d"),
                                    "action": st.column_config.TextColumn("Decision", width="large")})
    export(D["dq"], "data_checks", "the data-quality log")
    with st.container(border=True):
        st.subheader("How the forecast works")
        st.markdown(
            f"""
- **Granularity.** Every entity × cash group × direction (74 series) is forecast **by day**, then summed into
  Monday–Sunday weeks. Months and weeks never line up, so forecasting days is what puts the 25th-of-month netting
  and the month-end receipts into the right week.
- **Model ({best}).** For each series: a monthly level (median of the last 3 complete months, so one bonus month or
  one loan repayment doesn't distort it) × a day-of-month timing profile learned from history × a month-of-quarter
  factor (intercompany netting is larger in the first month of each quarter). Irregular flows (loans, interest,
  one-off other receipts) use their long-run monthly average. Dividends are not forecast: they are a board decision.
- **Baselines.** A 4-week moving average and a seasonal naive forecast (repeat last month). A damped trend was tried
  and dropped (mixed results).
- **Testing.** Rolling origin: 31 forecasts, one every Monday, each 4 weeks ahead, using only data before that Monday.
  Plus one 6-month forecast made on 5 May with January–April data.
- **Uncertainty.** P10–P90 ranges come from re-sampling whole 4-week blocks of the model's past errors, so a receipt
  that lands a week late (one week too low, the next too high) isn't counted as two separate misses.
- **Tools.** Python (pandas, NumPy), Plotly, Streamlit.
"""
        )
    with st.container(border=True):
        st.subheader("Limits")
        st.markdown(
            """
- Ten months of history: only three quarters to learn the quarterly pattern from, and no full year for seasonality.
- One fixed FX rate per entity, so currency risk is not modelled.
- Weekly timing is the hard part (cash-in error ~40% by week) even though monthly totals and balances are much tighter.
- Opening balances are assumed to be 1 Jan 2025; balances that go below zero imply overdraft or group funding not in the data.
- No invoice due dates or statuses in the data, so the dashboard forecasts payments rather than listing scheduled ones.
"""
        )

if page in ("Overview", "Cash drivers"):
    cols = ["date", "entity", "category", "category_group", "direction", "amount_usd", "amount_local", "currency",
            "doc_no", "header_text", "reference", "offset_account"]
    tx_out = tx[cols].copy()
    if hide_text:
        tx_out["header_text"] = "hidden"
    export(tx_out, f"transactions_{d0:%Y%m}_{d1:%Y%m}", f"the {len(tx_out):,} transactions in this selection")
