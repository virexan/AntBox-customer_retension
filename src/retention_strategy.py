
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent.parent
out = base / "outputs"

pred = pd.read_csv(out / "predictions.csv")
tx = pd.read_csv(out / "clean_transactions.csv")

tx["invoicedate"] = pd.to_datetime(tx["invoicedate"])
tx["customer_id"] = tx["customer_id"].astype(int)

cutoff = pd.Timestamp("2011-06-01")
start = cutoff - pd.Timedelta(days=90)

recent = tx[
    (tx["invoicedate"] >= start) &
    (tx["invoicedate"] < cutoff)
].copy()

spend = recent.groupby("customer_id")["revenue"].sum()

pred["last90_spend"] = pred["customer_id"].map(spend).fillna(0)

cost = 15
save_rate = 0.25
margin = 0.30
budget_pct = 0.20

pred["expected_value"] = (
    pred["ml_probability"] * save_rate *
    margin * pred["last90_spend"] - cost
)

pred["actual_value"] = (
    pred["churn"] * save_rate *
    margin * pred["last90_spend"] - cost
)

budget = max(1, int(len(pred) * budget_pct))

policies = {
    "Heuristic": "last90_spend",
    "Churn Only": "ml_probability",
    "Expected Value": "expected_value"
}

results = []
selected = {}

for name, col in policies.items():
    ranked = pred.sort_values(col, ascending=False)

    if name == "Expected Value":
        ranked = ranked[ranked[col] > 0]

    group = ranked.head(budget).copy()

    selected[name] = group

    results.append({
        "Policy": name,
        "Customers Targeted": len(group),
        "Expected Net Profit": group["expected_value"].sum(),
        "Simulated Net Profit": group["actual_value"].sum(),
        "Average Predicted Churn": group["ml_probability"].mean()
    })

result = pd.DataFrame(results)
result.to_csv(out / "retention_results.csv", index=False)

for name, group in selected.items():
    group.to_csv(out / f"targets_{name.lower().replace(' ', '_')}.csv", index=False)

print("\nRetention Strategy Comparison")
print(result.round(2).to_string(index=False))
print("\nBudget:", budget, "customers")
print("Saved retention results and customer lists.")
