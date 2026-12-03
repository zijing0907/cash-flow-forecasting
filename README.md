# Weekly cash flow forecasting and anomaly detection

A treasury-style cash monitor for a multi-entity business: weekly cash in and out, a 6-month weekly
forecast tested against what actually happened, and a prioritised review queue of unusual transactions.

The problem comes from **UM Datathon 2025** (problem statement by AstraZeneca, Dec 2025). I took part in the
competition; this repository is a full rebuild of the solution, done after the event.

> **About the data.** The dataset belongs to the organisers and is not included. The written results below show
> accuracy relative to a baseline and describe findings qualitatively; the screenshots show the dashboard running on
> the competition's masked dataset, with payer and payee names hidden. To reproduce the results, put the workbook at
> `data/raw/datathon_dataset.xlsx`; the dashboard then computes every figure locally.

## Dashboard preview

**Overview**: this month's cash in and out with the change from last month, and every week's cash in, cash out and net.

![Overview page: KPI cards with month-over-month change and a weekly cash in/out chart](docs/images/overview.png)

**Forecast**: the next 6 months of week-end cash, with a likely range and the chance of going below zero.

![Forecast page: actual week-end cash followed by a 6-month forecast with a P10–P90 range](docs/images/forecast.png)

**Unusual activity**: a prioritised review queue with the reason each transaction was flagged.

![Unusual activity page: priority counts and a table of flagged transactions with reasons](docs/images/unusual_activity.png)

## The problem

Finance needs short-term visibility of net cash and ending balances across several legal entities, plus simple
flags for transactions worth investigating. The brief asked for:

- a weekly cash flow forecast 1 month ahead (and ideally 6 months), compared with actuals using suitable metrics
- detection of unusual transactions and weeks (duplicates, spikes, drops)
- a dashboard finance teams can use to monitor weekly cash and triage irregularities

## The data

- ~84.5K SAP bank-account postings over ten months of 2025
- 8 legal entities in Asia-Pacific, 7 local currencies, converted to USD at one fixed rate per entity
- 19 cash categories (supplier payments, customer receipts, intercompany netting, payroll, tax, loans …) and an
  opening balance per entity

Every cleaning decision is logged and shown in the dashboard. Issues found and handled include category labels that
didn't match the mapping sheet (55 rows), categories missing from it (12 rows), postings whose sign contradicts their
category (463 rows), wrongly encoded text, document numbers that aren't unique keys, fully empty columns, and partial
first and last weeks (excluded from accuracy scoring).

## Approach

### Forecast by day, report by week

Cash in this business follows the calendar month: intercompany netting is settled late in the month and customer
receipts arrive in the last few days. Months and weeks never line up, so a weekly model can't learn that rhythm.
Every entity × cash group × direction (74 series) is therefore forecast **by day** and summed into Monday–Sunday weeks.

```
daily forecast = monthly level × day-of-month timing profile × month-of-quarter factor
```

- **Monthly level**: median of the last 3 complete months, so a single unusual month (a bonus payroll, a one-off
  loan repayment) doesn't distort it. Irregular flows (loans, interest, one-off receipts) use their long-run
  monthly average instead.
- **Timing profile**: the share of a month's cash that lands on each day, learned from history. Sparse series
  borrow strength from their group's profile (shrinkage).
- **Quarterly factor**: intercompany netting is larger in the first month of each quarter. The factor is estimated
  with medians, shrunk toward 1, and applied to routine flows only.
- Dividends are not forecast (a board decision, not a pattern). A damped trend was tested and dropped because results
  were mixed.

### Testing it honestly

- **Rolling origin**: a new 4-week forecast every Monday from March to September (31 forecasts), each using only data
  before that Monday.
- **6-month test**: one forecast made in early May from January–April data, scored over the following 25 weeks.
- **Metrics**: MAE for weekly net cash, WAPE for cash in and cash out separately, and the error in the ending balance.
  MAPE is not used because weekly net cash crosses zero.

Results (error index: seasonal naive = 100, lower is better):

| Method | Weekly net error | Cash-in WAPE | Cash-out WAPE | Balance error after 4 weeks | Balance error after 6 months |
|---|---:|---:|---:|---:|---:|
| 4-week moving average | 123 | 90% | 81% | 107 | 168 |
| Seasonal naive (repeat last month) | 100 | 60% | 52% | 100 | 100 |
| Timing profile (3-month mean) | 78 | 39% | 39% | 69 | 77 |
| **Timing profile (3-month median + quarterly)** | **76** | **40%** | **39%** | **62** | **17** |

The chosen model cuts the 4-week ending-balance error by 38% and the 6-month ending-balance error by 83% against the
seasonal naive baseline. Its weak spot is the exact week money lands: cash in is still about 40% off week by week,
even though balances are much tighter.

### Uncertainty

The 6-month forward forecast comes with P10–P90 ranges and a weekly chance of a negative balance. They come from a
block bootstrap: whole 4-week error paths from the rolling backtest are resampled and chained, so a receipt that
arrives a week late (one week too low, the next too high) isn't counted as two separate misses.

### Unusual activity

Each flag carries a plain-English reason and a priority, so the output is a review queue rather than a list of
statistical outliers:

- **Possible duplicate payments**: same entity, category and exact amount within 3 days (payments of $1K or more).
- **Unusually large**: modified z-score (median/MAD) of at least 3.5 on the log amount, compared only with the same
  entity's other $1K+ payments in that category. Using only material payments stops thousands of tiny lines from
  making every real payment look extreme.
- **Low priority**: sign reversals, zero-amount postings, unmapped categories and repeated receipts.
- **Weeks that broke the pattern**: actual net cash vs the 1-week-ahead forecast (robust z ≥ 3.5 and at least $250K),
  each labelled with its main driver. A flagged week with an offsetting miss next to it is labelled a **timing
  shift**, meaning money arrived or left a week early or late rather than being gained or lost. About half of the flagged
  weeks turned out to be timing shifts.

High- and medium-priority items come to roughly 0.1% of all transactions, a list a person can actually work through.

## What the analysis shows

- **Timing, not volume, drives the liquidity squeeze.** Intercompany netting, the largest outflow, is paid before
  most customers pay, so cash hits a low point late in every month and recovers at month end.
- **Quarter-start months are the riskiest.** Netting is larger then, so those netting weeks carry the highest chance
  of a negative balance in the forward forecast.
- **Moving the settlement date would remove the squeeze.** A what-if re-run of the year with netting settled on the
  last day of each month removes the recurring low point at group level and cuts entity-days below zero by 20%.
- **Entities differ a lot.** Some spend long stretches below zero and rely on group funding, which the per-entity
  views make visible.

## Recommendations

1. Settle intercompany netting after customer receipts (last business day or the 1st), or split it.
2. Pre-arrange funding for quarter-start netting weeks, sized to the low-case (P10) balance in the forecast.
3. Watch entities whose intercompany payments grow faster than their receipts, and plan their funding.
4. Clear possible duplicate payments before each payment run, and add the same rule to the run itself.
5. Re-forecast every Monday with the rolling 4-week view; refresh the 6-month view monthly.
6. Fix the data at source: consistent category names, UTF-8 text, counterparty IDs, project codes for capex.

## The dashboard

Five pages in a sidebar menu, with one filter bar on top (entity, month range, CSV export of what's on screen):
**Overview** (KPI cards with month-over-month change and trend lines, weekly cash in/out, balance, the average
month, month-by-month table), **Cash drivers** (monthly breakdown, opening-to-closing waterfall, day-of-month heatmap,
the netting what-if), **Forecast** (6-month forecast with ranges, next-4-weeks table and drivers, the backtest
against actuals, model comparison), **Unusual activity** (filterable review queue, weeks that broke the pattern) and
**Data & method**. A toggle hides payer/payee text for screenshots. Chart colours come from a colour-blind-checked
palette, and every chart has a table view.

The layout borrows ideas from commercial cash-flow dashboards, but only shows what bank postings can support: there
are no invoice due dates or statuses in the data, so it forecasts payments instead of listing scheduled ones.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python run_pipeline.py            # ~15 s: clean, backtest, forecast, flag, what-if
streamlit run dashboard/app.py
```

On macOS with Python 3.13+, `pip install -e .` can produce a hidden `.pth` file that Python skips; the two scripts
above add `src/` to the path themselves, so they work either way.

## Layout

```
src/cashflow/
  config.py      category → group mapping, entity labels
  data.py        load, clean, data-quality log, daily series
  forecast.py    baselines, timing-profile model, backtests, scoring, bootstrap ranges
  anomalies.py   transaction rules, robust z-scores, weekly pattern breaks
  scenario.py    what-if: netting settled at month end
  pipeline.py    runs everything and writes outputs/
  viz.py         chart colours and styling
dashboard/app.py Streamlit dashboard
run_pipeline.py
```

## Limits

- Ten months of history: three quarters to learn the quarterly pattern from, no full-year seasonality.
- One fixed FX rate per entity, so currency risk is not modelled.
- Opening balances are assumed to be at 1 January; balances below zero imply funding that isn't in the data.
- The what-if moves netting dates only; in reality counterparties' cash would move too.

**Tools:** Python, pandas, NumPy, Plotly, Streamlit.
