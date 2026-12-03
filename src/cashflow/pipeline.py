"""Run the full analysis and write every table the dashboard and notebook read.

    python -m cashflow.pipeline
"""

from __future__ import annotations

import json
import time

import pandas as pd

from . import anomalies, data, forecast, scenario
from .config import OUTPUTS, PROCESSED

ROLLING_HORIZON_WEEKS = 4  # 1 month ahead
LONG_ORIGIN = pd.Timestamp("2025-05-05")  # 6-month backtest: train Jan–Apr, test May–Oct
FORWARD_WEEKS = 26  # 6 months ahead


def main():
    t0 = time.time()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    sheets = data.load_raw()
    tx, opening, dq = data.clean(sheets)
    daily = data.daily_matrix(tx)
    first_full_week = tx["week"].min() + pd.Timedelta(days=7)
    last_full_week = tx["week"].max() - pd.Timedelta(days=7)
    print(f"cleaned {len(tx):,} rows, {daily.shape[1]} daily series ({time.time()-t0:.0f}s)")

    # Rolling 1-month-ahead backtest: a fresh 4-week forecast every Monday.
    first_origin = pd.Timestamp("2025-03-03")  # two complete months of history
    last_origin = last_full_week - pd.Timedelta(weeks=ROLLING_HORIZON_WEEKS - 1)
    origins = pd.date_range(first_origin, last_origin, freq="W-MON")
    rolling = forecast.run_backtest(daily, origins, ROLLING_HORIZON_WEEKS)
    print(f"rolling backtest: {len(origins)} origins ({time.time()-t0:.0f}s)")

    # One 6-month-ahead backtest.
    long_weeks = int((last_full_week - LONG_ORIGIN).days // 7 + 1)
    long = forecast.run_backtest(daily, [LONG_ORIGIN], long_weeks, last_full_week=last_full_week)
    print(f"6-month backtest: {long_weeks} weeks ({time.time()-t0:.0f}s)")

    roll_wk = forecast.weekly_net(rolling)
    long_wk = forecast.weekly_net(long)
    scores = pd.concat(
        [
            forecast.score(roll_wk).assign(test="Rolling 1-month ahead (4 weeks, every Monday)"),
            forecast.score(long_wk).assign(test=f"6-month ahead from {LONG_ORIGIN:%d %b} ({long_weeks} weeks)"),
        ]
    )
    month_end = forecast.cumulative_error(roll_wk)
    bal_err = month_end.groupby("model")["balance_error"].agg(
        balance_mae=lambda e: e.abs().mean(), balance_bias="mean"
    )
    long_end = forecast.cumulative_error(long_wk).set_index("model")["balance_error"]
    scores = scores.merge(bal_err, on="model", how="left")
    scores.loc[scores["test"].str.startswith("6-month"), "balance_mae"] = scores["model"].map(long_end.abs())
    scores.loc[scores["test"].str.startswith("6-month"), "balance_bias"] = scores["model"].map(long_end)

    # Pick the model with the smallest error in the ending balance 4 weeks ahead:
    # that is the number a treasury team actually plans with.
    roll_scores = scores[scores["test"].str.startswith("Rolling")]
    best = roll_scores.sort_values("balance_mae").iloc[0]["model"]
    print("model scores:\n", scores.round(3).to_string())
    print("best model:", best)

    # Forward 6-month forecast from the day after the data ends.
    origin = tx["date"].max() + pd.Timedelta(days=1)
    first_week = origin + pd.Timedelta(days=(7 - origin.weekday()) % 7)
    end = first_week + pd.Timedelta(weeks=FORWARD_WEEKS) - pd.Timedelta(days=1)
    fwd = forecast.forecast_forward(daily, origin, end, best)

    # Uncertainty bands per entity and in total, from this model's rolling errors.
    blocks_total = forecast.error_blocks(roll_wk[roll_wk["model"] == best])
    ent_roll = forecast.weekly_net(rolling[rolling["model"] == best], by=("model", "origin", "week", "entity"))
    actual_end = (
        opening.set_index("entity")["opening_usd"] + tx.groupby("entity")["amount_usd"].sum()
    )
    fwd_ent = forecast.weekly_net(fwd, by=("week", "entity"))
    bands = []
    for ent, g in fwd_ent.groupby("entity"):
        g = g.set_index("week").sort_index()
        blocks = forecast.error_blocks(ent_roll[ent_roll["entity"] == ent])
        b = forecast.bootstrap_bands(blocks, g["forecast_net"], actual_end[ent])
        bands.append(b.assign(entity=ent))
    tot = fwd_ent.groupby("week")["forecast_net"].sum().sort_index()
    bands.append(forecast.bootstrap_bands(blocks_total, tot, actual_end.sum()).assign(entity="All entities"))
    bands = pd.concat(bands, ignore_index=True)

    # Anomalies.
    flagged_tx = anomalies.flag_transactions(tx)
    one_step = rolling[(rolling["model"] == best) & (rolling["horizon"] == 1)]
    flagged_weeks, all_weeks = anomalies.flag_weeks(one_step)
    print(f"flagged {len(flagged_tx):,} transactions, {len(flagged_weeks)} weeks ({time.time()-t0:.0f}s)")

    # What-if: intercompany netting settled on the last day of the month.
    balances = scenario.daily_balances(tx, opening)
    print("netting at month end:", {k: round(v) for k, v in scenario.summary(balances).items()})

    # Weekly actuals for the dashboard.
    weekly_actual = (
        tx.groupby(["week", "entity", "category_group", "direction"])["amount_usd"].sum().reset_index()
    )
    weekly_actual["partial_week"] = (weekly_actual["week"] < first_full_week) | (
        weekly_actual["week"] > last_full_week
    )

    tx.to_parquet(PROCESSED / "transactions.parquet", index=False)
    opening.to_csv(PROCESSED / "opening_balances.csv", index=False)
    pd.DataFrame(dq).to_csv(OUTPUTS / "data_quality.csv", index=False)
    weekly_actual.to_parquet(OUTPUTS / "weekly_actual.parquet", index=False)
    rolling.to_parquet(OUTPUTS / "backtest_rolling.parquet", index=False)
    long.to_parquet(OUTPUTS / "backtest_6m.parquet", index=False)
    scores.to_csv(OUTPUTS / "model_scores.csv", index=False)
    month_end.to_csv(OUTPUTS / "rolling_month_end_error.csv", index=False)
    fwd.to_parquet(OUTPUTS / "forecast_forward.parquet", index=False)
    bands.to_parquet(OUTPUTS / "forecast_bands.parquet", index=False)
    flagged_tx.to_csv(OUTPUTS / "flagged_transactions.csv", index=False)
    flagged_weeks.to_csv(OUTPUTS / "flagged_weeks.csv", index=False)
    all_weeks.to_parquet(OUTPUTS / "weekly_errors.parquet", index=False)
    balances.to_parquet(OUTPUTS / "scenario_netting.parquet", index=False)
    meta = {
        "best_model": best,
        "data_start": str(tx["date"].min().date()),
        "data_end": str(tx["date"].max().date()),
        "first_full_week": str(first_full_week.date()),
        "last_full_week": str(last_full_week.date()),
        "rolling_origins": len(origins),
        "long_origin": str(LONG_ORIGIN.date()),
        "long_weeks": long_weeks,
        "forward_origin": str(origin.date()),
        "forward_first_week": str(first_week.date()),
        "forward_weeks": FORWARD_WEEKS,
    }
    (OUTPUTS / "run_info.json").write_text(json.dumps(meta, indent=2))
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
