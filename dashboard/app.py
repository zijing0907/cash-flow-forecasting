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

st.markdown(
    """
<style>
.tile {padding: 12px 14px; border: 1px solid rgba(11,11,11,0.10); border-radius: 8px; background: #fff; height: 100%;}
.tile-label {color: #666666; font-size: 13px;}
.tile-value {color: #191919; font-size: clamp(18px, 1.7vw, 26px); font-weight: 600; line-height: 1.3; white-space: nowrap;}
.tile-note {color: #666666; font-size: 12px; min-height: 1.2em;}
</style>
""",
    unsafe_allow_html=True,
)


def tiles(items):
    """Stat tiles: (label, value, note). Plain HTML so negative numbers read correctly."""
    for col, (label, value, note) in zip(st.columns(len(items)), items):
        col.markdown(
            f'<div class="tile"><div class="tile-label">{label}</div>'
            f'<div class="tile-value">{value}</div><div class="tile-note">{note}</div></div>',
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

# ------------------------------------------------------------------ filters

with st.sidebar:
    st.header("Filters")
    entity = st.selectbox(
        "Entity",
        [ALL] + sorted(D["tx"]["entity"].unique()),
        format_func=lambda e: ENTITY_LABEL.get(e, e),
    )
    hide_text = st.toggle(
        "Hide payer/payee text",
        value=True,
        help="Header text can contain customer names. Keep this on for screenshots.",
    )
    st.caption(
        f"Data: {pd.Timestamp(info['data_start']):%d %b} – {pd.Timestamp(info['data_end']):%d %b %Y}, "
        "8 entities, amounts in USD at a fixed rate per entity."
    )


def pick(df, col="entity"):
    return df if entity == ALL else df[df[col] == entity]


tx = pick(D["tx"])
opening = float(pick(D["opening"])["opening_usd"].sum())
data_end = pd.Timestamp(info["data_end"])


def weekly_actual(t: pd.DataFrame) -> pd.DataFrame:
    w = t.groupby("week")["amount_usd"].agg(
        inflow=lambda s: s[s > 0].sum(), outflow=lambda s: s[s < 0].sum(), net="sum"
    )
    w["balance"] = opening + w["net"].cumsum()
    w["week_end"] = (w.index + pd.Timedelta(days=6)).where(w.index + pd.Timedelta(days=6) <= data_end, data_end)
    return w.reset_index()


wk = weekly_actual(tx)

st.title("Cash flow monitor")
st.caption(
    f"{ENTITY_LABEL.get(entity, entity)} · weekly cash in and out, a 6-month forecast checked against actuals, "
    "and a review queue of unusual transactions."
)

tab_over, tab_drivers, tab_fc, tab_anom, tab_method = st.tabs(
    ["Overview", "Cash drivers", "Forecast", "Unusual activity", "Data & method"]
)

# ------------------------------------------------------------------ overview

with tab_over:
    low = wk.loc[wk["balance"].idxmin()]
    tiles([
        ("Cash on 1 Jan 2025", usd(opening), "opening balance"),
        (f"Cash on {data_end:%d %b %Y}", usd(wk["balance"].iloc[-1]), f"{usd(wk['net'].sum())} since 1 Jan"),
        ("Cash in, Jan–Oct", usd(wk["inflow"].sum()), f"{len(tx[tx['amount_usd'] > 0]):,} receipts"),
        ("Cash out, Jan–Oct", usd(-wk["outflow"].sum()), f"{len(tx[tx['amount_usd'] < 0]):,} payments"),
        ("Lowest week-end cash", usd(low["balance"]), f"week of {low['week']:%d %b}"),
    ])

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
    st.plotly_chart(viz.style(fig, 360), width="stretch", config=CHART)
    if entity == ALL:
        st.caption("Big payments go out in the second half of each month and customer receipts arrive in the last days, "
                   "so net cash swings from a deep negative week to a strong positive one every month.")

    left, right = st.columns(2)
    with left:
        st.subheader("Week-end cash balance")
        fig = go.Figure()
        fig.add_scatter(x=wk["week_end"], y=wk["balance"], mode="lines", line=dict(color=viz.BLUE, width=2),
                        fill="tozeroy", fillcolor=viz.BAND, hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra></extra>")
        st.plotly_chart(viz.style(fig, 320, legend=False), width="stretch", config=CHART)

    with right:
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
        st.plotly_chart(viz.style(fig, 320), width="stretch", config=CHART)
    st.caption(f"Running net cash from the 1st of the month, averaged over Jan–Oct. For this selection it bottoms out on "
               f"day {dmin}." + (" Across the group that is right after intercompany netting (24th–26th): the "
                                 "business pays the group before its customers pay it at month end." if entity == ALL else ""))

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

with tab_drivers:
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
    with left:
        st.subheader("From opening to closing cash, Jan–Oct")
        totals = tx.groupby("display_group")["amount_usd"].sum()
        order = [g for g in viz.INFLOW_STACK + viz.OUTFLOW_STACK if g in totals.index]
        order = list(dict.fromkeys(order))
        order = sorted(order, key=lambda g: -totals[g])
        closing = opening + totals.sum()
        fig = go.Figure(go.Waterfall(
            x=["Cash 1 Jan"] + order + [f"Cash {data_end:%d %b}"],
            y=[opening] + [totals[g] for g in order] + [closing],
            measure=["absolute"] + ["relative"] * len(order) + ["total"],
            increasing=dict(marker=dict(color=viz.INFLOW)),
            decreasing=dict(marker=dict(color=viz.OUTFLOW)),
            totals=dict(marker=dict(color="#3f4444")),
            connector=dict(line=dict(color=viz.AXIS, width=1)),
            text=[usd(opening)] + [usd(totals[g]) for g in order] + [usd(closing)],
            textposition="outside", textfont=dict(color=viz.INK, size=11),
            hovertemplate="%{x}: %{text}<extra></extra>",
        ))
        fig.update_xaxes(tickangle=-30)
        st.plotly_chart(viz.style(fig, 440, legend=False), width="stretch", config=CHART)

    with right:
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
        hovertemplate="%{y}, day %{x}: %{z:.1%} of its yearly total<extra></extra>",
    ))
    fig = viz.style(fig, 360, legend=False, ytickformat="")
    fig.update_xaxes(dtick=1, title="Day of month")
    fig.update_yaxes(zeroline=False, gridcolor="rgba(0,0,0,0)", autorange="reversed")
    st.plotly_chart(fig, width="stretch", config=CHART)
    st.caption("Each row adds up to 100%. Across the group, intercompany netting is mostly paid on the 24th–26th, "
               "customer receipts mostly land on the 27th–31st, and payroll mostly goes out on the 20th–27th.")

    st.subheader("What if intercompany netting were paid at month end?")
    sc = pick(D["scen"]).groupby("date")[["actual", "scenario"]].sum()
    fig = go.Figure()
    fig.add_scatter(x=sc.index, y=sc["actual"], name="Actual", mode="lines", line=dict(color=viz.INK, width=2),
                    hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>Actual</extra>")
    fig.add_scatter(x=sc.index, y=sc["scenario"], name="Netting paid on the last day of the month", mode="lines",
                    line=dict(color=viz.BLUE, width=2), hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>What-if</extra>")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(viz.style(fig, 360), width="stretch", config=CHART)
    st.caption(
        f"Daily cash for the same year with every intercompany netting payment moved to the last day of its month, "
        f"after most customer receipts. Lowest day: {usd(sc['actual'].min())} actual vs "
        f"{usd(sc['scenario'].min())} in the what-if. Days below zero: {int((sc['actual'] < 0).sum())} vs "
        f"{int((sc['scenario'] < 0).sum())}."
    )

    if entity == ALL:
        st.subheader("Each entity's week-end cash")
        ents = sorted(D["tx"]["entity"].unique())
        fig = make_subplots(rows=2, cols=4, shared_xaxes=True, subplot_titles=[ENTITY_LABEL[e] for e in ents],
                            vertical_spacing=0.16, horizontal_spacing=0.06)
        for i, e in enumerate(ents):
            te = D["tx"][D["tx"]["entity"] == e]
            ob = float(D["opening"].set_index("entity").loc[e, "opening_usd"])
            w = te.groupby("week")["amount_usd"].sum().cumsum() + ob
            r, cidx = divmod(i, 4)
            fig.add_scatter(x=w.index, y=w.values, mode="lines", line=dict(color=viz.BLUE, width=2), showlegend=False,
                            hovertemplate=f"{e} " + "%{x|%d %b}: %{y:$,.3s}<extra></extra>", row=r + 1, col=cidx + 1)
        fig = viz.style(fig, 460, legend=False)
        fig.update_annotations(font=dict(color=viz.INK, size=12))
        fig.update_xaxes(tickformat="%b", dtick="M2")
        st.plotly_chart(fig, width="stretch", config=CHART)
        lows = {e: D["scen"].loc[D["scen"]["entity"] == e, "actual"] for e in ents}
        dipped = [e for e, b in lows.items() if b.min() < 0]
        ended = [e for e, b in lows.items() if b.iloc[-1] < 0]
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

with tab_fc:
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
        ("Expected net cash, next 4 weeks", usd(fw.loc[next4, "net"].sum()),
         f"{next4[0]:%d %b} – {next4[-1] + pd.Timedelta(days=6):%d %b %Y}"),
        (f"Cash on {next4[-1] + pd.Timedelta(days=6):%d %b}", usd(near["balance_p50"].iloc[-1]),
         f"likely {usd(near['balance_p10'].iloc[-1])} to {usd(near['balance_p90'].iloc[-1])}"),
        ("Lowest week, next 6 months", usd(low_row["balance_p50"]),
         f"week of {low_row['week']:%d %b %Y} · {low_row['prob_negative']:.0%} chance below zero"),
        (f"Cash on {end_row['week_end']:%d %b %Y}", usd(end_row["balance_p50"]),
         f"likely {usd(end_row['balance_p10'])} to {usd(end_row['balance_p90'])}"),
    ])

    st.subheader("Week-end cash: actual and 6-month forecast")
    fig = go.Figure()
    x_band = [data_end] + list(bands["week_end"])
    last_bal = float(wk["balance"].iloc[-1])
    hi = [last_bal] + list(bands["balance_p90"])
    lo = [last_bal] + list(bands["balance_p10"])
    fig.add_scatter(x=x_band + x_band[::-1], y=hi + lo[::-1], fill="toself", fillcolor=viz.BAND, line=dict(width=0),
                    name="Likely range (P10–P90)", hoverinfo="skip")
    fig.add_scatter(x=wk["week_end"], y=wk["balance"], mode="lines", name="Actual", line=dict(color=viz.INK, width=2),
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

    st.subheader("Next 4 weeks")
    tbl = pd.DataFrame({
        "Week starting": [w.date() for w in next4],
        "Cash in": fw.loc[next4, "in"].values if "in" in fw else 0.0,
        "Cash out": fw.loc[next4, "out"].values if "out" in fw else 0.0,
        "Net": fw.loc[next4, "net"].values,
        "Week-end cash": near["balance_p50"].values,
        "Low case (P10)": near["balance_p10"].values,
        "Chance below zero": near["prob_negative"].values,
    })
    money = {k: st.column_config.NumberColumn(k + " (USD)", format="%,.0f") for k in ["Cash in", "Cash out", "Net", "Week-end cash", "Low case (P10)"]}
    st.dataframe(tbl, hide_index=True, width="stretch",
                 column_config=money | {"Chance below zero": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    st.subheader("What drives the next 4 weeks")
    drv = fwd[fwd["week"].isin(next4)].groupby("display_group")["forecast"].sum()
    drv = drv[drv.abs() > 1].sort_values()
    fig = go.Figure(go.Bar(
        y=drv.index, x=drv.values, orientation="h", marker_cornerradius=4,
        marker_color=[viz.INFLOW if v > 0 else viz.OUTFLOW for v in drv.values],
        text=[usd(v) for v in drv.values], textposition="outside", textfont=dict(color=viz.INK),
        hovertemplate="%{y}: %{x:$,.3s}<extra></extra>",
    ))
    fig = viz.style(fig, 320, legend=False, ytickformat="")
    span = max(abs(drv.min()), abs(drv.max()))
    fig.update_xaxes(tickformat="$~s", showgrid=True, gridcolor=viz.GRID, zeroline=True, zerolinecolor=viz.AXIS,
                     range=[-span * 1.25 if drv.min() < 0 else 0, span * 1.25 if drv.max() > 0 else 0])
    fig.update_yaxes(showgrid=False, zeroline=False)
    fig.update_traces(cliponaxis=False)
    st.plotly_chart(fig, width="stretch", config=CHART)
    st.caption("Forecast cash in (blue) and out (orange) by type over the next 4 weeks."
               + (" Customer receipts carry liquidity; intercompany netting and supplier payments are the main risk."
                  if entity == ALL else ""))

    st.divider()
    st.subheader("Does the model work? Forecast made on 5 May vs what happened")
    long = pick(D["long"])
    long = long[long["model"] == best]
    lw = long.groupby(["week", "sign"])[["forecast", "actual"]].sum().unstack(fill_value=0.0)
    lw_net = pd.DataFrame({"forecast": lw["forecast"].sum(axis=1), "actual": lw["actual"].sum(axis=1)})
    origin = pd.Timestamp(info["long_origin"])
    start_bal = opening + tx.loc[tx["date"] < origin, "amount_usd"].sum()
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        xe = lw_net.index + pd.Timedelta(days=6)
        fig.add_scatter(x=xe, y=start_bal + lw_net["actual"].cumsum(), name="Actual", mode="lines", line=dict(color=viz.INK, width=2),
                        hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>Actual</extra>")
        fig.add_scatter(x=xe, y=start_bal + lw_net["forecast"].cumsum(), name="Forecast", mode="lines", line=dict(color=viz.BLUE, width=2),
                        hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>Forecast</extra>")
        st.markdown("**Week-end cash**")
        st.plotly_chart(viz.style(fig, 340), width="stretch", config=CHART)
    with right:
        fig = go.Figure()
        fig.add_scatter(x=lw_net.index, y=lw_net["actual"], name="Actual", mode="lines", line=dict(color=viz.INK, width=2),
                        hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>Actual</extra>")
        fig.add_scatter(x=lw_net.index, y=lw_net["forecast"], name="Forecast", mode="lines", line=dict(color=viz.BLUE, width=2),
                        hovertemplate="%{x|%d %b}: %{y:$,.3s}<extra>Forecast</extra>")
        fig.update_layout(hovermode="x unified")
        st.markdown("**Weekly net cash**")
        st.plotly_chart(viz.style(fig, 340), width="stretch", config=CHART)
    gap = (lw_net["forecast"] - lw_net["actual"]).cumsum()
    st.caption(f"Trained on January–April only. Over the next {info['long_weeks']} weeks the forecast balance was off by "
               f"{usd(gap.abs().mean())} on average and finished {usd(abs(gap.iloc[-1]))} "
               f"{'above' if gap.iloc[-1] > 0 else 'below'} the actual balance. It catches the monthly rhythm (the dips "
               "line up), but exact receipt days still move by a week, so single weeks miss by more than the balance does.")

    st.subheader("Accuracy of each method (all entities)")
    sc = D["scores"].copy()
    sc["model"] = np.where(sc["model"] == best, "★ " + sc["model"], sc["model"])
    st.dataframe(
        sc[["test", "model", "net_mae", "inflow_wape", "outflow_wape", "balance_mae", "balance_bias"]],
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

# ------------------------------------------------------------------ anomalies

with tab_anom:
    ft = pick(D["flag_tx"])
    counts = ft["priority"].value_counts()
    dups = ft[ft["reasons"].str.contains("duplicate payment")]
    tiles([
        ("High priority", f"{int(counts.get('High', 0))}", "large or likely duplicate payments"),
        ("Medium priority", f"{int(counts.get('Medium', 0))}", "worth a look"),
        ("Low priority", f"{int(counts.get('Low', 0))}", "refunds, zero amounts, repeat receipts"),
        ("Possible duplicate payments", f"{len(dups)} lines", f"{usd(-dups['amount_usd'].sum())} paid out"),
    ])

    st.subheader("Transactions to review")
    rules = sorted({r for rs in D["flag_tx"]["reasons"] for r in rs.split(" | ")})
    f1, f2 = st.columns([1, 3])
    pr = f1.multiselect("Priority", ["High", "Medium", "Low"], default=["High", "Medium"])
    rl = f2.multiselect("Reason", rules, default=rules)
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
    st.download_button("Download this list (CSV)", out.to_csv(index=False).encode(), "transactions_to_review.csv", "text/csv")
    st.caption("Possible duplicates: same entity, category and exact amount within 3 days (payments of $1K+). "
               "Unusually large: more than 3.5 robust standard deviations above the entity's other $1K+ payments "
               "in that category. Low-priority items are mostly small refunds and zero-amount postings.")

    st.subheader("Weeks that broke the pattern")
    we = D["weeks"][D["weeks"]["entity"] == entity].sort_values("week")
    fwk = D["flag_wk"][D["flag_wk"]["entity"] == entity]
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
    st.plotly_chart(viz.style(fig, 360), width="stretch", config=CHART)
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

with tab_method:
    st.subheader("Data checks and what was done about them")
    st.dataframe(D["dq"], hide_index=True, width="stretch",
                 column_config={"check": "Check", "rows": st.column_config.NumberColumn("Rows", format="%,d"),
                                "action": st.column_config.TextColumn("Decision", width="large")})
    st.subheader("How the forecast works")
    st.markdown(
        f"""
- **Granularity.** Every entity × cash group × direction (74 series) is forecast **by day**, then summed into
  Monday–Sunday weeks. Months and weeks never line up, so forecasting days is what puts the 25th-of-month netting
  and the month-end receipts into the right week.
- **Model ({best}).** For each series: a monthly level (median of the last 3 complete months, so one bonus month or
  one loan repayment doesn't distort it) × a day-of-month timing profile learned from history × a month-of-quarter
  factor (intercompany netting is larger in the first month of each quarter). Irregular flows (loans, interest, one-off other receipts)
  use their long-run monthly average. Dividends are not forecast: they are a board decision.
- **Baselines.** A 4-week moving average and a seasonal naive forecast (repeat last month). A damped trend was tried and
  dropped (mixed results).
- **Testing.** Rolling origin: 31 forecasts, one every Monday, each 4 weeks ahead, using only data before that Monday.
  Plus one 6-month forecast made on 5 May with January–April data.
- **Uncertainty.** P10–P90 ranges come from re-sampling whole 4-week blocks of the model's past errors, so a receipt
  that lands a week late (one week too low, the next too high) isn't counted as two separate misses.
- **Tools.** Python (pandas, NumPy), Plotly, Streamlit.
"""
    )
    st.subheader("Limits")
    st.markdown(
        """
- Ten months of history: only three quarters to learn the quarterly pattern from, and no full year for seasonality.
- One fixed FX rate per entity, so currency risk is not modelled.
- Weekly timing is the hard part (cash-in error ~40% by week) even though monthly totals and balances are much tighter.
- Opening balances are assumed to be 1 Jan 2025; balances that go below zero imply overdraft or group funding not in the data.
"""
    )
