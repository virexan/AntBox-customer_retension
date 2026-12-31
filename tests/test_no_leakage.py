
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent.parent
file = base / "outputs" / "backtest_data.csv"

df = pd.read_csv(file)

df["cutoff"] = pd.to_datetime(df["cutoff"])
df["window_end"] = pd.to_datetime(df["window_end"])
df["first_order"] = pd.to_datetime(df["first_order"])

assert (df["first_order"] < df["cutoff"]).all()
assert (df["cutoff"] < df["window_end"]).all()
assert (df["recency"] >= 0).all()

for cutoff, group in df.groupby("cutoff"):
    assert group["first_order"].max() < cutoff

print("Leakage checks passed.")
