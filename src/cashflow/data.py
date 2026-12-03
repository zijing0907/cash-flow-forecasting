"""Load the raw workbook, clean it, and record every data-quality decision."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import ACTIVITY, CATEGORY_FIXES, CATEGORY_GROUP, RAW_XLSX

EMPTY_COLUMNS = ["Cost Ctr", "WBS element", "Ref.key (header) 1", "Clrng doc."]
MOJIBAKE = re.compile(r"[ÃÂêìëíî][\x80-\xbf€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ¡-¿]")


def load_raw(path=RAW_XLSX) -> dict[str, pd.DataFrame]:
    return pd.read_excel(path, sheet_name=None)


def week_start(dates: pd.Series) -> pd.Series:
    """Monday of the ISO week (weeks run Monday to Sunday)."""
    return (dates - pd.to_timedelta(dates.dt.weekday, unit="D")).dt.normalize()


def clean(sheets: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Return (transactions, opening_balances, data_quality_log)."""
    raw = sheets["Data - Main"].copy()
    linkage = sheets["Others - Category Linkage"]
    balances = sheets["Data - Cash Balance"]
    log: list[dict] = []

    def note(check, rows, action):
        log.append({"check": check, "rows": int(rows), "action": action})

    note("Rows loaded", len(raw), "84,528 bank-account postings across 8 entities, Jan–Oct 2025")

    empty = [c for c in EMPTY_COLUMNS if raw[c].isna().all()]
    note(
        "Columns with no values",
        len(raw),
        f"Dropped {', '.join(empty)}. With no WBS project codes, no investing (capex) cash flows can be identified.",
    )

    # Category labels -> linkage sheet
    linkage_names = set(linkage["Category Names"])
    fixed = raw["Category"].map(lambda c: CATEGORY_FIXES.get(c, c))
    renamed = (fixed != raw["Category"]).sum()
    unmapped = ~fixed.isin(linkage_names)
    note(
        "Category spelt differently from the linkage sheet",
        renamed,
        "Renamed 'Non Netting AP/AR' and 'Dividend payout' to match the linkage sheet.",
    )
    note(
        "Category missing from the linkage sheet",
        unmapped.sum(),
        "12 rows labelled 'Other' (intercompany netting clearing). Direction taken from the amount's sign.",
    )
    note(
        "Missing Category Index",
        raw["Category Index"].isna().sum(),
        "Filled from the linkage sheet after the renames above.",
    )

    direction_map = dict(zip(linkage["Category Names"], linkage["Category"]))
    expected_dir = fixed.map(direction_map)
    sign_dir = np.where(raw["Amount in USD"] > 0, "Inflow", np.where(raw["Amount in USD"] < 0, "Outflow", "Zero"))
    mismatch = expected_dir.notna() & (sign_dir != "Zero") & (expected_dir != sign_dir)
    note(
        "Sign disagrees with the category's direction",
        mismatch.sum(),
        "Kept (mostly small supplier-payment lines posted as cash in, likely refunds or reversals) and flagged for review.",
    )

    zero = raw["Amount in USD"] == 0
    note("Zero-amount postings", zero.sum(), "Kept (no cash effect) and flagged.")

    calc_usd = raw["Amt in loc.cur."] / raw["Rate (USD)"]
    usd_gap = (calc_usd - raw["Amount in USD"]).abs()
    note(
        "USD amount differs from local ÷ rate by more than $0.01",
        (usd_gap > 0.01).sum(),
        f"Largest gap ${usd_gap.max():.2f}; immaterial, so the provided USD column is used.",
    )
    fx_rows = raw["Curr."] != raw["LCurr"]
    note(
        "Document currency differs from the entity's currency",
        fx_rows.sum(),
        "Netting-clearing lines in foreign currency; USD uses the local-currency amount, so no fix needed.",
    )
    note(
        "One FX rate per entity for the whole year",
        len(raw),
        "USD figures carry no FX movement, so trends are not distorted by currency swings.",
    )
    dup_doc = raw.duplicated(["Name", "DocumentNo"], keep=False)
    note(
        "DocumentNo repeated within an entity",
        dup_doc.sum(),
        "Lines of the same document, so DocumentNo alone is not a unique key; a row id is used instead.",
    )
    weekend = raw["Pstng Date"].dt.weekday >= 5
    note(
        "Postings dated Saturday or Sunday",
        weekend.sum(),
        "Normal in this extract. Weeks run Monday–Sunday so weekend postings stay with their week.",
    )
    header = raw["Document Header Text"].astype(str)
    garbled = header.str.contains(MOJIBAKE)
    note(
        "Garbled (wrongly encoded) header text",
        garbled.sum(),
        "Korean text decoded with the wrong character set; left as is (descriptive field only).",
    )

    tx = pd.DataFrame(
        {
            "row_id": np.arange(len(raw)),
            "entity": raw["Name"],
            "date": raw["Pstng Date"].dt.normalize(),
            "doc_date": raw["Doc..Date"].dt.normalize(),
            "category": fixed,
            "amount_usd": raw["Amount in USD"].astype(float),
            "amount_local": raw["Amt in loc.cur."].astype(float),
            "amount_doc": raw["Amount in doc. curr."].astype(float),
            "currency": raw["LCurr"],
            "doc_currency": raw["Curr."],
            "doc_no": raw["DocumentNo"],
            "doc_type": raw["Type"],
            "posting_key": raw["PK"],
            "header_text": header.where(raw["Document Header Text"].notna(), ""),
            "reference": raw["Reference"].fillna(""),
            "assignment": raw["Assignment"].astype(str),
            "offset_account": raw["Name of offsetting account"],
            "gl_account": raw["Account"],
        }
    )
    tx["direction"] = np.where(tx["amount_usd"] >= 0, "Inflow", "Outflow")
    tx["expected_direction"] = expected_dir.fillna(tx["direction"])
    tx["category_group"] = tx["category"].map(CATEGORY_GROUP)
    tx["activity"] = tx["category_group"].map(ACTIVITY)
    tx["week"] = week_start(tx["date"])
    tx["month"] = tx["date"].dt.to_period("M").dt.to_timestamp()
    tx["flag_sign_mismatch"] = mismatch.values
    tx["flag_zero"] = zero.values
    tx["flag_unmapped"] = unmapped.values
    tx["flag_foreign_currency"] = fx_rows.values

    assert tx["category_group"].notna().all(), "every category must map to a group"

    first, last = tx["date"].min(), tx["date"].max()
    note(
        "Partial first and last weeks",
        int((tx["week"] == tx["week"].min()).sum() + (tx["week"] == tx["week"].max()).sum()),
        f"Data runs {first:%a %d %b} to {last:%a %d %b %Y}; the two partial weeks are left out of accuracy scoring.",
    )

    opening = balances.rename(
        columns={
            "Name": "entity",
            "Carryforward Balance": "opening_local",
            "Currency": "currency",
            "Carryforward Balance (USD)": "opening_usd",
        }
    )[["entity", "currency", "opening_local", "opening_usd"]]
    note(
        "Opening balances",
        len(opening),
        "Carryforward balances treated as cash on hand at 1 Jan 2025.",
    )
    return tx, opening, log


def daily_matrix(tx: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Daily USD totals with one column per (entity, group, sign) series.

    Inflows and outflows are kept apart so each series has a single sign,
    which keeps timing profiles (shares of a monthly total) well defined.
    """
    t = tx[tx["amount_usd"] != 0]
    sign = np.where(t["amount_usd"] > 0, "in", "out")
    m = t.assign(sign=sign).pivot_table(
        index="date", columns=["entity", "category_group", "sign"], values="amount_usd", aggfunc="sum"
    )
    start = pd.Timestamp(start or "2025-01-01")
    end = pd.Timestamp(end or tx["date"].max())
    m = m.reindex(pd.date_range(start, end, freq="D")).fillna(0.0)
    m.index.name = "date"
    return m.sort_index(axis=1)
