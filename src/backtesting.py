
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent.parent
data_dir = base / "data"
out_dir = base / "outputs"

files = list(data_dir.glob("*.xlsx")) + list(data_dir.glob("*.xls")) + list(data_dir.glob("*.csv"))

if not files:
    raise FileNotFoundError("No dataset found in data folder")

file = files[0]

if file.suffix.lower() == ".csv":
    df = pd.read_csv(file)
else:
    sheets = pd.read_excel(file, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)

df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

df = df.rename(columns={
    "invoiceno": "invoice",
    "stockcode": "stockcode",
    "invoicedate": "invoicedate",
    "customer_id": "customer_id"
})

df["invoice"] = df["invoice"].astype(str).str.strip()
df["invoicedate"] = pd.to_datetime(df["invoicedate"], errors="coerce")
df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce")

df = df.dropna(subset=["customer_id", "invoicedate", "quantity", "price"])
df["customer_id"] = df["customer_id"].astype(int)

df["is_cancel"] = df["invoice"].str.upper().str.startswith("C")
df["orig_invoice"] = df["invoice"].str.upper().str.replace(r"^C", "", regex=True)

sales = df[
    (~df["is_cancel"]) &
    (df["quantity"] > 0) &
    (df["price"] > 0)
].copy()

cancels = df[df["is_cancel"]].copy()

def make_data(cutoff, num):
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=90)
    start = cutoff - pd.Timedelta(days=365)

    hist = sales[
        (sales["invoicedate"] >= start) &
        (sales["invoicedate"] < cutoff)
    ].copy()

    old_cancels = cancels[cancels["invoicedate"] < cutoff]
    old_ids = set(old_cancels["orig_invoice"])

    hist = hist[~hist["invoice"].isin(old_ids)]

    future = sales[
        (sales["invoicedate"] >= cutoff) &
        (sales["invoicedate"] < end)
    ].copy()

    future_cancels = cancels[
        (cancels["invoicedate"] >= cutoff) &
        (cancels["invoicedate"] < end)
    ]

    future_ids = set(future_cancels["orig_invoice"])
    future = future[~future["invoice"].isin(future_ids)]

    if hist.empty:
        raise ValueError(f"No historical transactions for cutoff {cutoff.date()}")

    feat = hist.groupby("customer_id").agg(
        recency=("invoicedate", lambda x: (cutoff - x.max()).days),
        frequency=("invoice", "nunique"),
        monetary=("price", lambda x: 0),
        total_qty=("quantity", "sum"),
        first_order=("invoicedate", "min")
    ).reset_index()

    spend = hist.assign(
        revenue=hist["quantity"] * hist["price"]
    ).groupby("customer_id")["revenue"].sum()

    feat["monetary"] = feat["customer_id"].map(spend)

    orders = hist.assign(
        revenue=hist["quantity"] * hist["price"]
    ).groupby("customer_id").agg(
        total_spend=("revenue", "sum"),
        invoice_count=("invoice", "nunique")
    )

    feat["avg_order"] = feat["customer_id"].map(
        orders["total_spend"] / orders["invoice_count"]
    )

    active = set(future["customer_id"])
    feat["churn"] = (~feat["customer_id"].isin(active)).astype(int)
    feat["cutoff"] = cutoff
    feat["window_end"] = end

    feat.to_csv(out_dir / f"backtest_{num}.csv", index=False)

    print(f"\nBacktest {num}")
    print("Cutoff:", cutoff.date())
    print("Window end:", end.date())
    print("Customers:", len(feat))
    print("Churned:", int(feat["churn"].sum()))
    print("Retained:", int((feat["churn"] == 0).sum()))
    print("Churn rate:", round(feat["churn"].mean() * 100, 2), "%")

    return feat

b1 = make_data("2011-03-01", 1)
b2 = make_data("2011-06-01", 2)

all_data = pd.concat([b1, b2], ignore_index=True)
all_data.to_csv(out_dir / "backtest_data.csv", index=False)

print("\nCombined backtesting data saved.")
print("Total snapshots:", len(all_data))
