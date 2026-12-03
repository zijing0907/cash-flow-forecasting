"""Weekly cash flow forecasting.

All models forecast *daily* amounts for every (entity, group, sign) series and are
summed into Monday–Sunday weeks afterwards. Forecasting by day lets a model place
month-driven events (netting on the 25th, customer receipts at month end) in the
right week even though months and weeks never line up.

Models
------
MovingAverage     Baseline: average daily amount of the last 28 days, flat.
SeasonalNaive     Baseline: repeat last complete month day by day.
TimingProfile     Monthly level (mean or median of last k complete months) spread
                  over the month with a day-of-month timing profile learned from
                  history. Optional month-of-quarter factor for quarter-driven flows
                  (intercompany netting peaks in the first month of each quarter).

A damped linear trend on the monthly level was also tried. Results were mixed
(slightly worse in the rolling 1-month test, slightly better in the 6-month test
with the median level, clearly worse with the mean level), so the simpler model
without trend was kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import IRREGULAR, NOT_FORECAST

DAYS = np.arange(1, 32)


# ---------------------------------------------------------------- helpers


def complete_months(daily: pd.DataFrame, origin: pd.Timestamp) -> list[pd.Timestamp]:
    """Month starts whose every day is before `origin` and inside the data."""
    first = daily.index.min()
    months = pd.date_range(first.to_period("M").to_timestamp(), origin, freq="MS")
    out = []
    for m in months:
        end = m + pd.offsets.MonthEnd(0)
        if end < origin and end <= daily.index.max():
            out.append(m)
    return out


def spread(month_shape: pd.DataFrame, level, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Lay a 31-day shape onto calendar dates.

    month_shape: rows 1..31, one column per series (shares or amounts).
    level: scalar, Series per column, or callable(month_start) -> Series.
    Days past the end of a short month are folded into its last day so month-end
    flows are not lost in 28/30-day months.
    """
    frames = []
    for month, idx in pd.Series(dates, index=dates).groupby(dates.to_period("M")):
        n_days = month.days_in_month
        shape = month_shape.loc[1:n_days].copy()
        if n_days < 31:
            shape.loc[n_days] += month_shape.loc[n_days + 1 : 31].sum()
        lvl = level(month.to_timestamp()) if callable(level) else level
        values = shape.loc[idx.index.day].to_numpy() * (np.asarray(lvl) if not np.isscalar(lvl) else lvl)
        frames.append(pd.DataFrame(values, index=idx.index, columns=month_shape.columns))
    return pd.concat(frames)


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    week = daily.index - pd.to_timedelta(daily.index.weekday, unit="D")
    return daily.groupby(week).sum().rename_axis("week")


def _zero_not_forecast(df: pd.DataFrame) -> pd.DataFrame:
    mask = df.columns.get_level_values(1).isin(NOT_FORECAST)
    df.loc[:, mask] = 0.0
    return df


# ---------------------------------------------------------------- models


class MovingAverage:
    name = "4-week moving average"

    def fit(self, daily, origin):
        hist = daily[daily.index < origin].iloc[-28:]
        self.rate = hist.mean()
        return self

    def predict(self, dates):
        out = pd.DataFrame(np.tile(self.rate.to_numpy(), (len(dates), 1)), index=dates, columns=self.rate.index)
        return _zero_not_forecast(out)


class SeasonalNaive:
    name = "Seasonal naive (repeat last month)"

    def fit(self, daily, origin):
        months = complete_months(daily, origin)
        last = months[-1]
        block = daily.loc[last : last + pd.offsets.MonthEnd(0)]
        shape = block.groupby(block.index.day).sum().reindex(DAYS, fill_value=0.0)
        self.shape = shape
        return self

    def predict(self, dates):
        return _zero_not_forecast(spread(self.shape, 1.0, dates))


@dataclass
class TimingProfile:
    k: int = 3  # months used for the level
    agg: str = "mean"  # "median" ignores a single one-off month (bonus payroll, loan repayment)
    seasonal: bool = False  # month-of-quarter factor
    shrink: float = 5.0  # pull sparse series' profiles toward their group's profile

    def fit(self, daily, origin):
        months = complete_months(daily, origin)
        if not months:
            raise ValueError("need at least one complete month of history")
        hist = daily[daily.index < origin]
        in_complete = hist.index.to_period("M").to_timestamp().isin(months)
        h = hist[in_complete]

        # Day-of-month timing profile, pooled over all complete months.
        by_day = h.groupby(h.index.day).sum().reindex(DAYS, fill_value=0.0)
        own = by_day / by_day.sum().replace(0, np.nan)
        grp_days = by_day.T.groupby(level=[1, 2]).sum().T
        grp = grp_days / grp_days.sum().replace(0, np.nan)
        grp_for_series = grp.reindex(columns=pd.MultiIndex.from_arrays(
            [by_day.columns.get_level_values(1), by_day.columns.get_level_values(2)]))
        grp_for_series.columns = by_day.columns
        active_days = (h != 0).sum()
        w = active_days / (active_days + self.shrink)
        profile = own.fillna(0) * w + grp_for_series.fillna(0) * (1 - w)
        # Series with no history at all get a flat profile (level will be 0 anyway).
        profile.loc[:, profile.sum() <= 0] = 1 / 31
        self.profile = profile

        totals = h.resample("MS").sum().loc[months]
        self.factors = self._quarter_factors(totals) if self.seasonal else None
        if self.factors is not None:
            totals = totals / self._factor_rows(totals.index, totals.columns)
        recent = totals.iloc[-self.k :]
        self.level = recent.median() if self.agg == "median" else recent.mean()
        if self.agg == "median":
            # Irregular flows (one-off receipts, loan drawdowns and repayments) are not
            # routine: a recent burst says little about next month, and a median would
            # turn a repayment made in 3 months out of 10 into zero. Their long-run
            # monthly average is the expected amount, so the 6-month total is unbiased.
            irregular = totals.columns.get_level_values(1).isin(IRREGULAR)
            self.level[irregular] = totals.loc[:, irregular].mean()
        self.level[self.level.index.get_level_values(1).isin(NOT_FORECAST)] = 0.0
        return self

    def _quarter_factors(self, totals: pd.DataFrame) -> pd.DataFrame | None:
        """Month-of-quarter factor per (group, sign), pooled over entities."""
        pooled = totals.T.groupby(level=[1, 2]).sum().T
        moq = (pooled.index.month - 1) % 3 + 1
        counts = pd.Series(moq).value_counts()
        if len(counts) < 3 or counts.min() < 2:
            return None  # not enough quarters to estimate a pattern
        # Medians, so a single huge payment in one month
        # doesn't convince the model that every third month is expensive.
        typical = pooled.median().replace(0, np.nan)
        raw = pooled.groupby(moq).median() / typical
        weight = (counts / (counts + 2)).sort_index().to_numpy()[:, None]
        factors = 1 + weight * (raw.fillna(1) - 1)
        # Irregular flows have no calendar rhythm worth trusting from 3 data points.
        factors.loc[:, factors.columns.get_level_values(0).isin(IRREGULAR)] = 1.0
        return factors.clip(lower=0.2)

    def _factor_rows(self, month_index, columns) -> pd.DataFrame:
        moq = (month_index.month - 1) % 3 + 1
        rows = []
        for q in moq:
            f = self.factors.loc[q]
            rows.append([f.get((c[1], c[2]), 1.0) for c in columns])
        return pd.DataFrame(rows, index=month_index, columns=columns)

    def predict(self, dates):
        def level_for(month_start):
            if self.factors is None:
                return self.level
            f = self._factor_rows(pd.DatetimeIndex([month_start]), self.level.index).iloc[0]
            return self.level * f

        return spread(self.profile, level_for, dates)


MODELS = {
    "Moving average": lambda: MovingAverage(),
    "Seasonal naive": lambda: SeasonalNaive(),
    "Timing profile (3-month mean)": lambda: TimingProfile(agg="mean"),
    "Timing profile (3-month median + quarterly)": lambda: TimingProfile(agg="median", seasonal=True),
}


# ---------------------------------------------------------------- backtests


def _long(weekly_fc: pd.DataFrame, weekly_act: pd.DataFrame | None, **tags) -> pd.DataFrame:
    fc = weekly_fc.stack(level=[0, 1, 2], future_stack=True).rename("forecast")
    out = fc.to_frame()
    if weekly_act is not None:
        out["actual"] = weekly_act.reindex(columns=weekly_fc.columns, fill_value=0.0).stack(
            level=[0, 1, 2], future_stack=True
        )
    out = out.reset_index()
    out.columns = ["week", "entity", "category_group", "sign"] + list(out.columns[4:])
    for k, v in tags.items():
        out.insert(0, k, v)
    return out


def run_backtest(daily, origins, horizon_weeks, models=MODELS, last_full_week=None) -> pd.DataFrame:
    """Forecast `horizon_weeks` from each origin (a Monday) and pair with actuals."""
    rows = []
    for origin in pd.DatetimeIndex(origins):
        dates = pd.date_range(origin, periods=7 * horizon_weeks, freq="D")
        if last_full_week is not None:
            dates = dates[dates < last_full_week + pd.Timedelta(days=7)]
        actual = to_weekly(daily.reindex(dates).fillna(0.0))
        for name, make in models.items():
            model = make().fit(daily, origin)
            fc = to_weekly(model.predict(dates))
            df = _long(fc, actual, model=name, origin=origin)
            df["horizon"] = ((df["week"] - origin).dt.days // 7 + 1).astype(int)
            rows.append(df)
    return pd.concat(rows, ignore_index=True)


def forecast_forward(daily, origin, end, model_name) -> pd.DataFrame:
    model = MODELS[model_name]().fit(daily, origin)
    dates = pd.date_range(origin, end, freq="D")
    return _long(to_weekly(model.predict(dates)), None, model=model_name, origin=pd.Timestamp(origin))


# ---------------------------------------------------------------- scoring


def weekly_net(df: pd.DataFrame, by=("model", "origin", "week")) -> pd.DataFrame:
    """Collapse series into weekly inflow, outflow and net for forecast and actual."""
    by = list(by)
    cols = [c for c in ("forecast", "actual") if c in df.columns]
    g = df.groupby(by + ["sign"])[cols].sum().unstack("sign", fill_value=0.0)
    out = pd.DataFrame(index=g.index)
    for c in cols:
        out[f"{c}_in"] = g[(c, "in")] if (c, "in") in g.columns else 0.0
        out[f"{c}_out"] = g[(c, "out")] if (c, "out") in g.columns else 0.0
        out[f"{c}_net"] = out[f"{c}_in"] + out[f"{c}_out"]
    return out.reset_index()


def score(wk: pd.DataFrame, group=("model",)) -> pd.DataFrame:
    """Accuracy metrics on weekly totals.

    MAPE is avoided: weekly net cash crosses zero, which makes percentage errors explode.
    WAPE (sum of absolute errors / sum of actuals) is used for inflows and outflows,
    which never change sign, and MAE / RMSE / bias in USD for net cash.
    """
    group = list(group)

    def f(d):
        err = d["forecast_net"] - d["actual_net"]
        return pd.Series(
            {
                "weeks": len(d),
                "net_mae": err.abs().mean(),
                "net_rmse": np.sqrt((err**2).mean()),
                "net_bias": err.mean(),
                "inflow_wape": (d["forecast_in"] - d["actual_in"]).abs().sum() / d["actual_in"].abs().sum(),
                "outflow_wape": (d["forecast_out"] - d["actual_out"]).abs().sum() / d["actual_out"].abs().sum(),
            }
        )

    return wk.groupby(group).apply(f, include_groups=False).reset_index()


def cumulative_error(wk: pd.DataFrame) -> pd.DataFrame:
    """Error in the ending balance after the whole horizon, per model and origin."""
    g = wk.groupby(["model", "origin"])[["forecast_net", "actual_net"]].sum()
    g["balance_error"] = g["forecast_net"] - g["actual_net"]
    return g.reset_index()


def error_blocks(wk: pd.DataFrame) -> np.ndarray:
    """Each backtest origin's 4-week path of (actual - forecast) weekly net errors."""
    wk = wk.sort_values(["origin", "week"]).assign(err=lambda d: d["actual_net"] - d["forecast_net"])
    blocks = [g["err"].to_numpy() for _, g in wk.groupby("origin")]
    n = min(len(b) for b in blocks)
    return np.vstack([b[:n] for b in blocks])


def bootstrap_bands(blocks: np.ndarray, base_net: pd.Series, start_balance: float, n_paths=4000, seed=7):
    """P10/P50/P90 for weekly net and ending balance.

    Whole 4-week error paths from the rolling backtest are resampled and chained
    (a block bootstrap). Keeping weeks together matters: a receipt that lands a
    week late makes one week too low and the next too high, and resampling single
    weeks independently would treat those offsetting errors as if they piled up.
    """
    rng = np.random.default_rng(seed)
    # Centre the errors: the bands show spread around the forecast. Past bias is
    # reported separately in the accuracy table rather than baked into the bands.
    blocks = blocks - blocks.mean()
    horizon = len(base_net)
    per_path = -(-horizon // blocks.shape[1])
    picks = rng.integers(0, len(blocks), size=(n_paths, per_path))
    draws = blocks[picks].reshape(n_paths, -1)[:, :horizon]
    net_paths = base_net.to_numpy()[None, :] + draws
    bal_paths = start_balance + net_paths.cumsum(axis=1)
    q = lambda a, p: np.percentile(a, p, axis=0)
    return pd.DataFrame(
        {
            "week": base_net.index,
            "net_p10": q(net_paths, 10),
            "net_p50": base_net.to_numpy(),
            "net_p90": q(net_paths, 90),
            "balance_p10": q(bal_paths, 10),
            "balance_p50": start_balance + base_net.cumsum().to_numpy(),
            "balance_p90": q(bal_paths, 90),
            "prob_negative": (bal_paths < 0).mean(axis=0),
        }
    )
