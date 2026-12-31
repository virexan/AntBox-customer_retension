"""Pure Python analytics engine for AntBox Customer Retention Intelligence v2.0.

All functions load compact precomputed artifacts in outputs/ (no runtime dependency
on the 45 MB Excel file or 75 MB clean_transactions.csv) so the app launches fast
on Streamlit Community Cloud.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"

MODEL_FEATURES = ["recency", "frequency", "monetary", "total_qty", "avg_order"]

FEATURE_LABELS = {
    "recency": "Recency (days)",
    "frequency": "Order frequency (365d)",
    "monetary": "Monetary value (365d, £)",
    "total_qty": "Total units (365d)",
    "avg_order": "Avg order value (365d, £)",
}

POLICY_LABELS = {
    "Policy A": "Policy A — Heuristic",
    "Policy B": "Policy B — Churn Only",
    "Policy C": "Policy C — Expected Value",
}


def load_dashboard_bundle(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    """Load all lightweight precomputed artifacts required by the 4-page dashboard."""
    required_files = [
        "dashboard_summary.json",
        "eval_customers.csv",
        "calibration_bins.csv",
        "drift_report.csv",
        "drift_distributions.csv",
        "segment_audit.csv",
    ]
    missing = [name for name in required_files if not (out_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing precomputed dashboard artifact(s): {', '.join(missing)}. "
            "Run `python src/precompute_dashboard.py` to generate them."
        )

    summary = json.loads((out_dir / "dashboard_summary.json").read_text(encoding="utf-8"))
    eval_df = pd.read_csv(out_dir / "eval_customers.csv")
    eval_df["customer_id"] = eval_df["customer_id"].astype("int64")
    cal_bins = pd.read_csv(out_dir / "calibration_bins.csv")
    drift_report = pd.read_csv(out_dir / "drift_report.csv")
    drift_dist = pd.read_csv(out_dir / "drift_distributions.csv")
    segment_audit = pd.read_csv(out_dir / "segment_audit.csv")

    return {
        "summary": summary,
        "eval_customers": eval_df,
        "calibration_bins": cal_bins,
        "drift_report": drift_report,
        "drift_distributions": drift_dist,
        "segment_audit": segment_audit,
    }


def _value_column(value_basis: str) -> str:
    return "pred_next90_spend" if value_basis == "Predicted next-90d spend" else "last90_spend"


def evaluate_policies(
    eval_df: pd.DataFrame,
    *,
    budget_gbp: float,
    offer_cost_gbp: float,
    margin: float,
    save_rate: float,
    value_basis: str = "Last 90d spend",
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate Policy A (Heuristic), Policy B (Churn Only), and Policy C (Expected Value).

    Strictly preserves src/retention_strategy.py definitions and never exceeds budget_gbp.
    When value_basis == 'Last 90d spend' and assumptions equal (£13,005 / £15 / 30% / 25%),
    results reconcile identically (0.0 diff) with outputs/retention_results.csv.
    """
    val_col = _value_column(value_basis)
    df = eval_df.copy()
    df["selected_value"] = df[val_col].astype(float)

    # Expected (decision-time, uses predicted ml_probability only — never actual churn)
    df["expected_retained_rev"] = df["ml_probability"] * save_rate * df["selected_value"]
    df["expected_contribution"] = df["expected_retained_rev"] * margin
    df["expected_value"] = df["expected_contribution"] - offer_cost_gbp

    # Retrospective simulated realized (uses actual churn label for evaluation ONLY)
    df["actual_saves"] = df["churn"] * save_rate
    df["actual_retained_rev"] = df["churn"] * save_rate * df["selected_value"]
    df["actual_contribution"] = df["actual_retained_rev"] * margin
    df["actual_value"] = df["actual_contribution"] - offer_cost_gbp

    if budget_gbp <= 0:
        max_n = 0
    elif offer_cost_gbp <= 0:
        max_n = len(df)
    else:
        max_n = min(len(df), int(np.floor(budget_gbp / offer_cost_gbp)))

    policy_specs = [
        ("Policy A", "selected_value", False),
        ("Policy B", "ml_probability", False),
        ("Policy C", "expected_value", True),
    ]

    rows = []
    selected: dict[str, pd.DataFrame] = {}
    for code, sort_col, positive_only in policy_specs:
        ranked = df.sort_values(sort_col, ascending=False)
        if positive_only:
            ranked = ranked[ranked["expected_value"] > 0]
        grp = ranked.head(max_n).copy()
        selected[code] = grp

        n = len(grp)
        spend = float(n * offer_cost_gbp)
        exp_saves = float((grp["ml_probability"] * save_rate).sum()) if n else 0.0
        exp_save_rate = (exp_saves / n) if n else 0.0
        exp_ret_rev = float(grp["expected_retained_rev"].sum()) if n else 0.0
        exp_net_profit = float(grp["expected_value"].sum()) if n else 0.0
        exp_roi = (exp_net_profit / spend * 100.0) if spend > 0 else np.nan

        sim_saves = float(grp["actual_saves"].sum()) if n else 0.0
        sim_save_rate = (sim_saves / n) if n else 0.0
        sim_net_profit = float(grp["actual_value"].sum()) if n else 0.0
        sim_roi = (sim_net_profit / spend * 100.0) if spend > 0 else np.nan

        rows.append(
            {
                "Policy Code": code,
                "Policy": POLICY_LABELS[code],
                "Customers targeted": n,
                "Campaign spend (£)": spend,
                "Budget utilization": (spend / budget_gbp) if budget_gbp > 0 else 0.0,
                "Expected saves": exp_saves,
                "Save rate": exp_save_rate,
                "Expected retained revenue (£)": exp_ret_rev,
                "Expected net profit (£)": exp_net_profit,
                "ROI (%)": exp_roi,
                "Simulated saves": sim_saves,
                "Simulated save rate": sim_save_rate,
                "Simulated net profit (£)": sim_net_profit,
                "Simulated ROI (%)": sim_roi,
                "Avg predicted churn": float(grp["ml_probability"].mean()) if n else 0.0,
            }
        )

    return pd.DataFrame(rows), selected


def compute_bootstrap_ci(
    group: pd.DataFrame,
    *,
    offer_cost_gbp: float,
    save_rate: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Reproducible bootstrap 95% CIs on a policy's selected customer evaluation set.

    Separates expected (model-predicted) and simulated realized (actual churn label) intervals.
    """
    n = len(group)
    if n == 0:
        empty = {"lower": 0.0, "estimate": 0.0, "upper": 0.0}
        return {
            "expected_profit": empty,
            "simulated_profit": empty,
            "expected_save_rate": empty,
            "simulated_save_rate": empty,
        }

    rng = np.random.default_rng(seed)
    exp_val = group["expected_value"].to_numpy(dtype=float)
    sim_val = group["actual_value"].to_numpy(dtype=float)
    exp_save = (group["ml_probability"].to_numpy(dtype=float) * save_rate)
    sim_save = (group["churn"].to_numpy(dtype=float) * save_rate)

    idx = rng.integers(0, n, size=(n_boot, n))
    boot_exp_profit = exp_val[idx].sum(axis=1)
    boot_sim_profit = sim_val[idx].sum(axis=1)
    boot_exp_sr = exp_save[idx].mean(axis=1)
    boot_sim_sr = sim_save[idx].mean(axis=1)

    def _pack(point: float, samples: np.ndarray) -> dict[str, float]:
        lo, hi = np.quantile(samples, [0.025, 0.975])
        return {"lower": float(lo), "estimate": float(point), "upper": float(hi)}

    return {
        "expected_profit": _pack(float(exp_val.sum()), boot_exp_profit),
        "simulated_profit": _pack(float(sim_val.sum()), boot_sim_profit),
        "expected_save_rate": _pack(float(exp_save.mean()), boot_exp_sr),
        "simulated_save_rate": _pack(float(sim_save.mean()), boot_sim_sr),
    }


def compute_breakeven_heatmap(
    eval_df: pd.DataFrame,
    policy_code: str,
    *,
    budget_gbp: float,
    offer_cost_gbp: float,
    value_basis: str = "Last 90d spend",
    save_rates: list[float] | None = None,
    margins: list[float] | None = None,
) -> tuple[list[float], list[float], list[list[float]]]:
    """Compute expected net profit (£) grid over (save_rate, margin) combinations.

    Returns (save_rates, margins, z_values) where each item is [x_idx, y_idx, profit].
    """
    srs = save_rates or [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    mgs = margins or [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

    val_col = _value_column(value_basis)
    if budget_gbp <= 0:
        max_n = 0
    elif offer_cost_gbp <= 0:
        max_n = len(eval_df)
    else:
        max_n = min(len(eval_df), int(np.floor(budget_gbp / offer_cost_gbp)))

    z_data: list[list[float]] = []
    for y_idx, mg in enumerate(mgs):
        for x_idx, sr in enumerate(srs):
            if policy_code == "Policy A":
                grp = eval_df.sort_values(val_col, ascending=False).head(max_n)
            elif policy_code == "Policy B":
                grp = eval_df.sort_values("ml_probability", ascending=False).head(max_n)
            else:
                ev_tmp = eval_df["ml_probability"] * sr * mg * eval_df[val_col] - offer_cost_gbp
                grp = eval_df.assign(_ev=ev_tmp).sort_values("_ev", ascending=False)
                grp = grp[grp["_ev"] > 0].head(max_n)

            if grp.empty:
                profit = 0.0
            else:
                profit = float(
                    (grp["ml_probability"] * sr * mg * grp[val_col] - offer_cost_gbp).sum()
                )
            z_data.append([x_idx, y_idx, round(profit, 2)])

    return srs, mgs, z_data


def evaluate_customer_decision(
    eval_df: pd.DataFrame,
    customer_id: int,
    *,
    budget_gbp: float,
    offer_cost_gbp: float,
    margin: float,
    save_rate: float,
    value_basis: str = "Last 90d spend",
) -> dict[str, Any]:
    """Compute economic TARGET / SKIP decision for one actual test customer."""
    _, selected = evaluate_policies(
        eval_df,
        budget_gbp=budget_gbp,
        offer_cost_gbp=offer_cost_gbp,
        margin=margin,
        save_rate=save_rate,
        value_basis=value_basis,
    )
    ev_grp = selected["Policy C"]
    row = eval_df[eval_df["customer_id"] == int(customer_id)].iloc[0]

    val_col = _value_column(value_basis)
    future_val = float(row[val_col])
    prob = float(row["ml_probability"])
    exp_retained_rev = prob * save_rate * future_val
    exp_contribution = exp_retained_rev * margin
    exp_net_val = exp_contribution - offer_cost_gbp

    in_ev_budget = int(customer_id) in set(ev_grp["customer_id"].astype(int))
    if exp_net_val > 0 and in_ev_budget:
        decision = "TARGET"
        reason = (
            f"Positive expected net value (£{exp_net_val:,.2f} > £0) and ranks inside the "
            f"£{budget_gbp:,.0f} campaign budget ({len(ev_grp):,} slots under Policy C)."
        )
    elif exp_net_val > 0 and not in_ev_budget:
        decision = "SKIP"
        reason = (
            f"Positive expected net value (£{exp_net_val:,.2f}), but falls outside the current "
            f"£{budget_gbp:,.0f} budget cap (higher-EV customers take priority)."
        )
    else:
        decision = "SKIP"
        reason = (
            f"Expected retained contribution (£{exp_contribution:,.2f}) does not cover the "
            f"£{offer_cost_gbp:,.2f} offer cost (net expected value: £{exp_net_val:,.2f})."
        )

    shap_rows = []
    for feat in MODEL_FEATURES:
        s_val = float(row[f"shap_{feat}"])
        shap_rows.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "value": float(row[feat]),
                "shap_value": s_val,
                "direction": "Increases churn risk" if s_val >= 0 else "Decreases churn risk",
            }
        )
    shap_df = pd.DataFrame(shap_rows).sort_values("shap_value", key=np.abs, ascending=True)

    return {
        "row": row,
        "decision": decision,
        "reason": reason,
        "value_basis": value_basis,
        "selected_value": future_val,
        "expected_retained_rev": exp_retained_rev,
        "expected_contribution": exp_contribution,
        "offer_cost_gbp": offer_cost_gbp,
        "expected_net_value": exp_net_val,
        "estimated_value_if_retained": float(row["pred_next90_spend"]),
        "pi_low": float(row["spend_pi_low"]),
        "pi_high": float(row["spend_pi_high"]),
        "shap_df": shap_df,
        "shap_base_value": float(row["shap_base_value"]),
        "shap_sum_logit": float(row["shap_base_value"]) + float(shap_df["shap_value"].sum()),
    }
