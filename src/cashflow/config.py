"""Paths, category mappings and labels shared by the pipeline, notebook and dashboard."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_XLSX = ROOT / "data" / "raw" / "datathon_dataset.xlsx"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

# The main sheet spells a few categories differently from the "Category Linkage" sheet.
CATEGORY_FIXES = {
    "Non Netting AP": "Non-Netting AP",
    "Non Netting AR": "Non-Netting AR",
    "Dividend payout": "Dividend Payout",
}

# Business-level groups used for forecasting and the dashboard.
CATEGORY_GROUP = {
    "AR": "Customer receipts",
    "Non-Netting AR": "Customer receipts",
    "Netting AR": "Intercompany receipts",
    "AP": "Supplier payments",
    "Non-Netting AP": "Supplier payments",
    "Netting AP": "Intercompany payments",
    "Payroll": "Payroll & statutory",
    "Statutory contribution": "Payroll & statutory",
    "Tax payable": "Tax & customs",
    "Custom and Duty": "Tax & customs",
    "Other receipt": "Other operating",
    "Interest income": "Other operating",
    "Bank charges": "Other operating",
    "Other": "Other operating",
    "Loan receipt": "Loans & interest",
    "Loan payment": "Loans & interest",
    "Loan payment and interest charges": "Loans & interest",
    "Interest charges": "Loans & interest",
    "Dividend Payout": "Dividends",
}

ACTIVITY = {g: "Operating" for g in set(CATEGORY_GROUP.values())}
ACTIVITY["Loans & interest"] = "Financing"
ACTIVITY["Dividends"] = "Financing"

# Dividends happened twice in ten months and are a board decision, so they are not
# extrapolated from history: the forecast assumes none unless one is announced.
NOT_FORECAST = {"Dividends"}

# Lumpy, non-routine flows: the model uses their average over all history rather
# than the last three months (one big one-off receipt says little about next month).
IRREGULAR = {"Other operating", "Loans & interest"}

GROUP_ORDER = [
    "Customer receipts",
    "Intercompany receipts",
    "Other operating",
    "Supplier payments",
    "Intercompany payments",
    "Payroll & statutory",
    "Tax & customs",
    "Loans & interest",
    "Dividends",
]

ENTITY_LABEL = {
    "ID10": "ID10 · Indonesia",
    "KR10": "KR10 · Korea",
    "MY10": "MY10 · Malaysia",
    "PH10": "PH10 · Philippines",
    "SS10": "SS10 · (MYR entity)",
    "TH10": "TH10 · Thailand",
    "TW10": "TW10 · Taiwan",
    "VN20": "VN20 · Vietnam",
}
