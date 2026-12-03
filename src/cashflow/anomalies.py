"""Flag transactions and weeks that finance should review.

Every flag carries a plain-English reason and a priority so the output works as a
triage queue rather than a raw list of statistical outliers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PRIORITY_RANK = {"High": 3, "Medium": 2, "Low": 1}
DUP_WINDOW_DAYS = 3
DUP_MIN_USD = 1_000
OUTLIER_Z = 3.5
OUTLIER_MIN_USD = 10_000
MATERIAL_USD = 1_000
MIN_HISTORY = 20


def robust_z(x: pd.Series) -> pd.Series:
    """Modified z-score (Iglewicz & Hoaglin): median/MAD, so outliers don't hide each other."""
    med = x.median()
    mad = (x - med).abs().median()
    if mad == 0 or np.isnan(mad):
        return pd.Series(0.0, index=x.index)
    return 0.6745 * (x - med) / mad


def _near_repeats(df: pd.DataFrame, keys: list[str]) -> pd.Series:
    """True for rows that share `keys` with another row posted within the window."""
    hit = pd.Series(False, index=df.index)
    for _, g in df.groupby(keys, sort=False):
        if len(g) < 2:
            continue
        d = g["date"].sort_values()
        gap_prev = d.diff().dt.days
        gap_next = -d.diff(-1).dt.days
        close = (gap_prev <= DUP_WINDOW_DAYS) | (gap_next <= DUP_WINDOW_DAYS)
        hit.loc[close[close].index] = True
    return hit


def flag_transactions(tx: pd.DataFrame) -> pd.DataFrame:
    """Return one row per flagged transaction with reasons and priority."""
    t = tx.copy()
    t["abs_usd"] = t["amount_usd"].abs()
    reasons: dict[int, list[tuple[str, str]]] = {}

    def add(mask, reason, priority):
        pr = priority if callable(priority) else (lambda r: priority)
        for idx in t.index[mask]:
            reasons.setdefault(idx, []).append((reason, pr(t.loc[idx])))

    big = t["abs_usd"] >= DUP_MIN_USD
    out = t[big & (t["amount_usd"] < 0)]
    dup_out = _near_repeats(out, ["entity", "category", "amount_local"])
    add(
        t.index.isin(dup_out[dup_out].index),
        f"Possible duplicate payment: same entity, category and exact amount within {DUP_WINDOW_DAYS} days",
        lambda r: "High" if r["abs_usd"] >= 10_000 else "Medium",
    )
    inn = t[big & (t["amount_usd"] > 0)]
    dup_in = _near_repeats(inn, ["entity", "category", "amount_local", "header_text"])
    add(
        t.index.isin(dup_in[dup_in].index),
        f"Repeated receipt: same payer text and exact amount within {DUP_WINDOW_DAYS} days",
        "Low",
    )

    # Unusually large amounts: compared on a log scale with the entity's other
    # material (>= $1k) payments in the same category. Using only material rows
    # stops thousands of tiny AP lines from making every real payment look extreme.
    material = t[t["abs_usd"] >= MATERIAL_USD]
    logamt = np.log10(material["abs_usd"])
    z = pd.Series(0.0, index=t.index)
    for _, g in material.groupby(["entity", "category"]):
        if len(g) >= MIN_HISTORY:
            z.loc[g.index] = robust_z(logamt.loc[g.index]).fillna(0)
    t["amount_z"] = z
    add(
        (z >= OUTLIER_Z) & (t["abs_usd"] >= OUTLIER_MIN_USD),
        "Unusually large for this entity and category",
        lambda r: "High" if r["abs_usd"] >= 250_000 else "Medium",
    )

    add(t["flag_unmapped"], "Category not in the category linkage table", "Medium")
    add(
        t["flag_sign_mismatch"],
        "Cash moved in the opposite direction to its category (refund or reversal?)",
        "Low",
    )
    add(t["flag_zero"], "Zero-amount posting", "Low")

    if not reasons:
        return t.iloc[0:0]

    flagged = t.loc[list(reasons)].copy()
    flagged["reasons"] = [" | ".join(r for r, _ in reasons[i]) for i in flagged.index]
    flagged["rule_count"] = [len(reasons[i]) for i in flagged.index]
    flagged["priority"] = [
        max((p for _, p in reasons[i]), key=PRIORITY_RANK.get) for i in flagged.index
    ]
    flagged["priority_rank"] = flagged["priority"].map(PRIORITY_RANK)
    flagged = flagged.sort_values(["priority_rank", "abs_usd"], ascending=[False, False])
    cols = [
        "priority", "entity", "date", "category", "category_group", "amount_usd", "amount_local",
        "currency", "reasons", "doc_no", "header_text", "reference", "offset_account", "amount_z",
        "rule_count", "priority_rank", "row_id",
    ]
    return flagged[cols].reset_index(drop=True)


def flag_weeks(one_step: pd.DataFrame, z_threshold=3.5, min_usd=250_000) -> pd.DataFrame:
    """Weeks whose actual net cash was far from the 1-week-ahead forecast.

    one_step: backtest rows (horizon 1) for a single model, at series level.
    """
    s = one_step.assign(error=one_step["actual"] - one_step["forecast"])
    ent = s.groupby(["entity", "week"])[["forecast", "actual", "error"]].sum().reset_index()
    tot = s.groupby("week")[["forecast", "actual", "error"]].sum().reset_index().assign(entity="All entities")
    weeks = pd.concat([ent, tot], ignore_index=True)
    weeks["z"] = weeks.groupby("entity")["error"].transform(robust_z)

    drivers = (
        pd.concat(
            [
                s.groupby(["entity", "week", "category_group"])["error"].sum().reset_index(),
                s.groupby(["week", "category_group"])["error"].sum().reset_index().assign(entity="All entities"),
            ]
        )
        .assign(abs_err=lambda d: d["error"].abs())
        .sort_values("abs_err", ascending=False)
        .drop_duplicates(["entity", "week"])
        .rename(columns={"category_group": "main_driver", "error": "driver_error"})[
            ["entity", "week", "main_driver", "driver_error"]
        ]
    )
    weeks = weeks.merge(drivers, on=["entity", "week"], how="left").sort_values(["entity", "week"])
    # A big miss next to an opposite miss of similar size is money arriving or
    # leaving a week early/late, not money gained or lost.
    weeks["prev_error"] = weeks.groupby("entity")["error"].shift(1)
    weeks["next_error"] = weeks.groupby("entity")["error"].shift(-1)

    def offsets(err, other):
        return (np.sign(other) == -np.sign(err)) & (other.abs() >= 0.5 * err.abs())

    timing = offsets(weeks["error"], weeks["prev_error"]) | offsets(weeks["error"], weeks["next_error"])
    flagged = weeks[(weeks["z"].abs() >= z_threshold) & (weeks["error"].abs() >= min_usd)].copy()
    flagged["type"] = np.where(
        timing.loc[flagged.index],
        "Timing shift (offset by the next/previous week)",
        np.where(flagged["error"] > 0, "More cash than expected", "Less cash than expected"),
    )
    flagged = flagged.drop(columns=["prev_error", "next_error"])
    weeks = weeks.drop(columns=["prev_error", "next_error"])
    flagged = flagged.rename(columns={"forecast": "expected_net", "actual": "actual_net"})
    return flagged.sort_values(["entity", "week"]).reset_index(drop=True), weeks
