"""Chart styling shared by the dashboard.

Colours come from a colour-blind-checked categorical palette (validated for the
stack orders used here). Text never uses a series colour; tables sit under every
chart because four of the hues are below 3:1 contrast on white.
"""

from __future__ import annotations

import plotly.graph_objects as go

SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
INFLOW, OUTFLOW = BLUE, ORANGE
BAND = "rgba(37,125,224,0.12)"
STATUS_SERIOUS = "#f18a59"
STATUS_CRITICAL = "#dc3c3d"

# Eight display groups, each with a fixed colour (colour follows the group, never its rank).
DISPLAY_GROUP = {
    "Customer receipts": "Customer receipts",
    "Intercompany receipts": "Intercompany receipts",
    "Supplier payments": "Supplier payments",
    "Intercompany payments": "Intercompany payments",
    "Payroll & statutory": "Payroll & statutory",
    "Tax & customs": "Tax & customs",
    "Loans & interest": "Financing (loans, interest, dividends)",
    "Dividends": "Financing (loans, interest, dividends)",
    "Other operating": "Other operating",
}
GROUP_COLOR = {
    "Customer receipts": BLUE,
    "Intercompany payments": ORANGE,
    "Supplier payments": AQUA,
    "Payroll & statutory": YELLOW,
    "Tax & customs": MAGENTA,
    "Intercompany receipts": GREEN,
    "Financing (loans, interest, dividends)": VIOLET,
    "Other operating": RED,
}
# Stack orders checked with the palette validator (adjacent pairs pass CVD checks).
INFLOW_STACK = ["Customer receipts", "Intercompany receipts", "Financing (loans, interest, dividends)", "Other operating"]
OUTFLOW_STACK = [
    "Intercompany payments", "Supplier payments", "Payroll & statutory", "Tax & customs",
    "Financing (loans, interest, dividends)", "Other operating",
]


def usd(x: float, digits: int = 1) -> str:
    """$1.2M / $45.6K / $820 with sign in front."""
    if x is None:
        return "–"
    sign = "−" if x < 0 else ""
    a = abs(x)
    if a >= 1e6:
        return f"{sign}${a/1e6:,.{digits}f}M"
    if a >= 1e3:
        return f"{sign}${a/1e3:,.{digits}f}K"
    return f"{sign}${a:,.0f}"


def style(fig: go.Figure, height=380, legend=True, ytickformat="$~s") -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK, size=13),
        margin=dict(l=8, r=8, t=36 if legend else 12, b=8),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(family=FONT, color=INK, size=12)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(color=INK_2, size=12), title=None),
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS, tickfont=dict(color=INK_2), title=None)
    fig.update_yaxes(
        gridcolor=GRID, gridwidth=1, zeroline=True, zerolinecolor=AXIS, zerolinewidth=1,
        tickfont=dict(color=INK_2), tickformat=ytickformat, title=None,
    )
    return fig
