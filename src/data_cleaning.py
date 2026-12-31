
from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent.parent
data_dir = base / "data"
out_dir = base / "outputs"

out_dir.mkdir(exist_ok=True)

files = list(data_dir.glob("*.xlsx")) + list(data_dir.glob("*.xls")) + list(data_dir.glob("*.csv"))

if not files:
    raise FileNotFoundError("No dataset found inside the data folder.")

file = files[0]

if file.suffix.lower() == ".csv":
    df = pd.read_csv(file, encoding="latin1")
else:
    sheets = pd.read_excel(file, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)

df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

needed = [
    "invoice", "stockcode", "description", "quantity",
    "invoicedate", "price", "customer_id", "country"
]

missing = [col for col in needed if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["invoice"] = df["invoice"].astype(str).str.strip()
df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce")
df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["invoicedate"] = pd.to_datetime(
    df["invoicedate"], errors="coerce", dayfirst=True
)

raw_rows = len(df)
raw_sales = (df["quantity"] * df["price"]).sum()

df = df.dropna(subset=["customer_id"])
id_rows = len(df)

df = df[~df["invoice"].str.upper().str.startswith("C")]
cancel_rows = len(df)

df = df[(df["quantity"] > 0) & (df["price"] > 0)]
valid_rows = len(df)

date_missing = df["invoicedate"].isna().sum()
df = df.dropna(subset=["invoicedate"])
date_rows = len(df)

dup_rows = df.duplicated().sum()
df = df.drop_duplicates()

df["customer_id"] = df["customer_id"].astype("int64")
df["revenue"] = df["quantity"] * df["price"]

clean_rows = len(df)
clean_sales = df["revenue"].sum()

inv = df.groupby(["customer_id", "invoice"], as_index=False).agg(
    order_value=("revenue", "sum"),
    order_date=("invoicedate", "max")
)

cust = df.groupby("customer_id").agg(
    total_spend=("revenue", "sum"),
    total_qty=("quantity", "sum"),
    orders=("invoice", "nunique"),
    first_order=("invoicedate", "min"),
    last_order=("invoicedate", "max"),
    countries=("country", "nunique")
).reset_index()

avg = inv.groupby("customer_id")["order_value"].mean().reset_index(
    name="avg_order_value"
)

cust = cust.merge(avg, on="customer_id", how="left")

limit = cust["total_qty"].quantile(0.99)
cust["wholesale_flag"] = cust["total_qty"] >= limit

quality = pd.DataFrame({
    "metric": [
        "Original rows",
        "After missing customer IDs",
        "After cancelled invoices",
        "After invalid quantity and price",
        "After missing invoice dates",
        "Final clean rows",
        "Missing customer ID rows removed",
        "Cancelled invoice rows removed",
        "Invalid quantity or price rows removed",
        "Missing invoice date rows removed",
        "Exact duplicate rows removed",
        "Original revenue",
        "Clean revenue",
        "Unique customers",
        "Wholesale customers flagged"
    ],
    "value": [
        raw_rows,
        id_rows,
        cancel_rows,
        valid_rows,
        date_rows,
        clean_rows,
        raw_rows - id_rows,
        id_rows - cancel_rows,
        cancel_rows - valid_rows,
        date_missing,
        dup_rows,
        raw_sales,
        clean_sales,
        cust["customer_id"].nunique(),
        cust["wholesale_flag"].sum()
    ]
})

df.to_csv(out_dir / "clean_transactions.csv", index=False)
cust.to_csv(out_dir / "customer_data.csv", index=False)
quality.to_csv(out_dir / "data_quality_report.csv", index=False)

print("Data cleaning completed.")
print(f"Original rows: {raw_rows}")
print(f"Clean rows: {clean_rows}")
print(f"Unique customers: {len(cust)}")
print(f"Original revenue: {raw_sales:.2f}")
print(f"Clean revenue: {clean_sales:.2f}")
print(f"Duplicate rows removed: {dup_rows}")
print(f"Wholesale customers flagged: {cust['wholesale_flag'].sum()}")
print("\nData quality report:")
print(quality.to_string(index=False))
