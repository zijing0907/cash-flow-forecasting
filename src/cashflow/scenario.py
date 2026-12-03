"""What-if: settle intercompany netting on the last day of the month.

Netting is paid before most customer receipts arrive, which creates a recurring
low point in the middle of each month. This re-runs the daily balance path with
every netting payment moved to the last calendar day of its month (after the
receipts), everything else unchanged.
"""

from __future__ import annotations

import pandas as pd

NETTING_CATEGORY = "Netting AP"


def daily_balances(tx: pd.DataFrame, opening: pd.DataFrame) -> pd.DataFrame:
    """Daily end-of-day balance per entity for the actual data and the scenario."""
    days = pd.date_range(tx["date"].min().to_period("M").to_timestamp(), tx["date"].max(), freq="D")
    moved = tx.copy()
    is_netting = moved["category"] == NETTING_CATEGORY
    moved.loc[is_netting, "date"] = moved.loc[is_netting, "date"] + pd.offsets.MonthEnd(0)
    moved = moved[moved["date"] <= tx["date"].max()]

    start = opening.set_index("entity")["opening_usd"]
    frames = []
    for name, data in (("actual", tx), ("scenario", moved)):
        flows = data.pivot_table(index="date", columns="entity", values="amount_usd", aggfunc="sum")
        flows = flows.reindex(days).fillna(0.0)
        bal = flows.cumsum() + start.reindex(flows.columns)
        frames.append(bal.stack().rename(name))
    out = pd.concat(frames, axis=1).reset_index()
    out.columns = ["date", "entity", "actual", "scenario"]
    return out


def summary(balances: pd.DataFrame) -> dict:
    """Group-level lowest balance and days below zero, actual vs scenario."""
    group = balances.groupby("date")[["actual", "scenario"]].sum()
    entity_days = balances.assign(
        actual_neg=balances["actual"] < 0, scenario_neg=balances["scenario"] < 0
    )[["actual_neg", "scenario_neg"]].sum()
    return {
        "group_low_actual": float(group["actual"].min()),
        "group_low_scenario": float(group["scenario"].min()),
        "entity_days_below_zero_actual": int(entity_days["actual_neg"]),
        "entity_days_below_zero_scenario": int(entity_days["scenario_neg"]),
    }
