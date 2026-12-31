"""Business analytics, ML diagnostics, and report builders for RETENSA.

All calculations are pure Python (no Streamlit calls) so they can be
cached by the UI layer and verified independently against outputs/*.csv.
"""

from __future__ import annotations

from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

EVAL_CUTOFF = pd.Timestamp("2011-06-01")
TRAIN_CUTOFF = pd.Timestamp("2011-03-01")
LAST90_START = EVAL_CUTOFF - pd.Timedelta(days=90)
LOOKBACK_START = EVAL_CUTOFF - pd.Timedelta(days=365)

# Baseline scenario assumptions preserved verbatim from src/retention_strategy.py
DEFAULT_COST = 15.0
DEFAULT_SAVE_RATE = 0.25
DEFAULT_MARGIN = 0.30
DEFAULT_BUDGET_PCT = 0.20

# Configurable default operational risk thresholds (not statistically validated optima)
DEFAULT_HIGH_RISK_THRESHOLD = 0.70
DEFAULT_MEDIUM_RISK_THRESHOLD = 0.40
DEFAULT_HIGH_VALUE_QUANTILE = 0.75

MODEL_FEATURES = ["recency", "frequency", "monetary", "total_qty", "avg_order"]

RISK_ORDER = ["High Risk", "Medium Risk", "Low Risk"]
RISK_COLORS = {
    "High Risk": "#DC2626",
    "Medium Risk": "#D97706",
    "Low Risk": "#16A34A",
}

DEFAULT_ACTION_MAP: dict[tuple[str, str], str] = {
    ("High Risk", "High Value"): "Personalized retention outreach",
    ("High Risk", "Standard Value"): "Automated re-engagement",
    ("Medium Risk", "High Value"): "Loyalty incentives",
    ("Medium Risk", "Standard Value"): "Re-engagement campaign",
    ("Low Risk", "High Value"): "Customer relationship maintenance",
    ("Low Risk", "Standard Value"): "Standard lifecycle nurture",
}

DEFAULT_COST_MAP: dict[str, float] = {
    "Personalized retention outreach": 35.0,
    "Automated re-engagement": 5.0,
    "Loyalty incentives": 20.0,
    "Re-engagement campaign": 3.0,
    "Customer relationship maintenance": 10.0,
    "Standard lifecycle nurture": 2.0,
}

# Transparent default weights: (churn probability, monetary value, frequency)
DEFAULT_PRIORITY_WEIGHTS: tuple[float, float, float] = (0.45, 0.40, 0.15)

FEATURE_LABELS = {
    "recency": "Recency (days since last order)",
    "frequency": "Order frequency (365-day)",
    "monetary": "Monetary value (365-day)",
    "total_qty": "Total units ordered (365-day)",
    "avg_order": "Average order value (365-day)",
}


def load_raw_outputs(out_dir: Path = OUTPUT_DIR) -> dict[str, pd.DataFrame]:
    """Load existing pipeline outputs without modifying any source files."""
    required = {
        "predictions": "predictions.csv",
        "metrics": "model_metrics.csv",
        "retention_results": "retention_results.csv",
        "backtest_1": "backtest_1.csv",
        "backtest_2": "backtest_2.csv",
        "customer_data": "customer_data.csv",
        "data_quality": "data_quality_report.csv",
        "targets_ev": "targets_expected_value.csv",
        "targets_heuristic": "targets_heuristic.csv",
        "targets_churn_only": "targets_churn_only.csv",
    }
    data: dict[str, pd.DataFrame] = {}
    for key, filename in required.items():
        path = out_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Required pipeline output missing: {path}")
        data[key] = pd.read_csv(path)

    tx_path = out_dir / "clean_transactions.csv"
    if not tx_path.exists():
        raise FileNotFoundError(f"Required transaction file missing: {tx_path}")
    tx = pd.read_csv(
        tx_path,
        usecols=[
            "invoice",
            "stockcode",
            "description",
            "quantity",
            "invoicedate",
            "price",
            "customer_id",
            "country",
            "revenue",
        ],
        parse_dates=["invoicedate"],
    )
    tx["customer_id"] = tx["customer_id"].astype("int64")
    data["transactions"] = tx
    return data


def build_customer_frame(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join evaluated predictions with strictly pre-cutoff features (< 2011-06-01)."""
    pred = raw["predictions"].copy()
    pred["customer_id"] = pred["customer_id"].astype("int64")

    b2 = raw["backtest_2"][
        ["customer_id", "frequency", "total_qty", "avg_order", "first_order", "cutoff", "window_end"]
    ].copy()
    b2["customer_id"] = b2["customer_id"].astype("int64")
    b2["first_order"] = pd.to_datetime(b2["first_order"])
    b2["cutoff"] = pd.to_datetime(b2["cutoff"])
    b2["window_end"] = pd.to_datetime(b2["window_end"])

    df = pred.merge(b2, on="customer_id", how="left")
    df["tenure_days"] = (df["cutoff"] - df["first_order"]).dt.days.clip(lower=0)

    tx = raw["transactions"]
    pre_tx = tx[tx["invoicedate"] < EVAL_CUTOFF]

    # Exact 90-day pre-cutoff spend (matches src/retention_strategy.py identically)
    recent_tx = pre_tx[pre_tx["invoicedate"] >= LAST90_START]
    last90_spend = recent_tx.groupby("customer_id")["revenue"].sum()
    df["last90_spend"] = df["customer_id"].map(last90_spend).fillna(0.0)

    # Full pre-cutoff historical spend (clean_transactions.csv, no future leakage)
    hist_spend = pre_tx.groupby("customer_id")["revenue"].sum()
    df["historical_revenue"] = df["customer_id"].map(hist_spend).fillna(df["monetary"])

    # Primary pre-cutoff country
    country_mode = (
        pre_tx.groupby(["customer_id", "country"])["invoice"]
        .nunique()
        .reset_index(name="inv_cnt")
        .sort_values(["customer_id", "inv_cnt", "country"], ascending=[True, False, True])
        .drop_duplicates(subset=["customer_id"])
        .set_index("customer_id")["country"]
    )
    df["country"] = df["customer_id"].map(country_mode).fillna("Unknown")

    # Pre-cutoff wholesale candidate flag (99th pct of 365-day total_qty)
    qty_cutoff = df["total_qty"].quantile(0.99)
    df["wholesale_candidate"] = df["total_qty"] >= qty_cutoff

    # Exact baseline EV/actual value formulas from src/retention_strategy.py
    df["expected_value"] = (
        df["ml_probability"] * DEFAULT_SAVE_RATE * DEFAULT_MARGIN * df["last90_spend"]
        - DEFAULT_COST
    )
    df["actual_value"] = (
        df["churn"] * DEFAULT_SAVE_RATE * DEFAULT_MARGIN * df["last90_spend"]
        - DEFAULT_COST
    )
    return df


def enrich_customers(
    customers: pd.DataFrame,
    *,
    high_threshold: float = DEFAULT_HIGH_RISK_THRESHOLD,
    medium_threshold: float = DEFAULT_MEDIUM_RISK_THRESHOLD,
    value_quantile: float = DEFAULT_HIGH_VALUE_QUANTILE,
    action_map: dict[tuple[str, str], str] | None = None,
    cost_map: dict[str, float] | None = None,
    weights: tuple[float, float, float] = DEFAULT_PRIORITY_WEIGHTS,
) -> pd.DataFrame:
    """Apply configurable risk tiers, value segments, actions, and priority scores.

    Priority score uses percentile-rank normalization (0 to 1) across the evaluated
    cohort so variables on different scales (probability, $, order count) can be
    combined cleanly without outliers dominating the score:

        Priority = 100 * (w_prob * pct_prob + w_val * pct_val + w_freq * pct_freq) / w_sum
    """
    df = customers.copy()
    if medium_threshold > high_threshold:
        medium_threshold = high_threshold

    df["risk_category"] = np.select(
        [
            df["ml_probability"] >= high_threshold,
            df["ml_probability"] >= medium_threshold,
        ],
        ["High Risk", "Medium Risk"],
        default="Low Risk",
    )

    val_threshold = float(df["monetary"].quantile(value_quantile)) if len(df) else 0.0
    df["value_tier"] = np.where(df["monetary"] >= val_threshold, "High Value", "Standard Value")
    df["value_threshold"] = val_threshold
    df["customer_segment"] = df["risk_category"] + " + " + df["value_tier"]

    actions = action_map or DEFAULT_ACTION_MAP
    costs = cost_map or DEFAULT_COST_MAP
    df["recommended_action"] = [
        actions.get((r, v), "Review manually")
        for r, v in zip(df["risk_category"], df["value_tier"])
    ]
    df["est_campaign_cost"] = df["recommended_action"].map(costs).fillna(DEFAULT_COST)

    # Simple, transparent weighted percentile-rank priority score (0-100)
    w_prob, w_val, w_freq = weights
    w_sum = w_prob + w_val + w_freq
    if w_sum <= 0 or df.empty:
        df["priority_score"] = 0.0
    else:
        p_prob = df["ml_probability"].rank(pct=True)
        p_val = df["monetary"].rank(pct=True)
        p_freq = df["frequency"].rank(pct=True)
        raw_score = (w_prob * p_prob + w_val * p_val + w_freq * p_freq) / w_sum
        df["priority_score"] = (raw_score * 100.0).round(2)

    return df


def explain_customer_risk(cust_row: pd.Series, cohort: pd.DataFrame) -> str:
    """Build a plain-English risk explanation comparing this customer to cohort medians."""
    med_rec = float(cohort["recency"].median())
    med_freq = float(cohort["frequency"].median())
    med_mon = float(cohort["monetary"].median())

    reasons = []
    if cust_row["recency"] > med_rec:
        reasons.append(f"longer gap since last order ({int(cust_row['recency'])}d vs cohort median {med_rec:.0f}d)")
    else:
        reasons.append(f"more recent purchase ({int(cust_row['recency'])}d vs cohort median {med_rec:.0f}d)")

    if cust_row["frequency"] < med_freq:
        reasons.append(f"fewer orders ({int(cust_row['frequency'])} vs median {med_freq:.0f})")
    else:
        reasons.append(f"stronger order frequency ({int(cust_row['frequency'])} vs median {med_freq:.0f})")

    if cust_row["monetary"] >= med_mon:
        reasons.append(f"above-median 365d spend (${cust_row['monetary']:,.0f} vs median ${med_mon:,.0f})")
    else:
        reasons.append(f"below-median 365d spend (${cust_row['monetary']:,.0f} vs median ${med_mon:,.0f})")

    return (
        f"Customer {int(cust_row['customer_id'])} has a predicted 90-day churn probability of "
        f"{cust_row['ml_probability']:.1%} ({cust_row['risk_category']}). Key signals vs cohort: "
        + "; ".join(reasons)
        + ". This is a model estimate from historical data, not proof of future churn."
    )


def compute_risk_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate customer counts, churn rates, and historical monetary exposure by risk."""
    total_customers = len(df)
    total_monetary = float(df["monetary"].sum()) if total_customers else 0.0
    rows = []
    for cat in RISK_ORDER:
        sub = df[df["risk_category"] == cat]
        n = len(sub)
        m_sum = float(sub["monetary"].sum()) if n else 0.0
        rows.append(
            {
                "risk_category": cat,
                "customers": n,
                "customer_share": (n / total_customers) if total_customers else 0.0,
                "avg_predicted_churn": float(sub["ml_probability"].mean()) if n else 0.0,
                "actual_churn_rate": float(sub["churn"].mean()) if n else 0.0,
                "monetary_365d": m_sum,
                "revenue_share": (m_sum / total_monetary) if total_monetary else 0.0,
                "avg_monetary": float(sub["monetary"].mean()) if n else 0.0,
                "last90_spend": float(sub["last90_spend"].sum()) if n else 0.0,
                "high_value_customers": int((sub["value_tier"] == "High Value").sum()) if n else 0,
            }
        )
    return pd.DataFrame(rows)


def compute_revenue_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute transparent, documented historical revenue exposure metrics."""
    high = df[df["risk_category"] == "High Risk"]
    med = df[df["risk_category"] == "Medium Risk"]
    low = df[df["risk_category"] == "Low Risk"]
    at_risk = df[df["risk_category"].isin(["High Risk", "Medium Risk"])]
    hv_at_risk = at_risk[at_risk["value_tier"] == "High Value"]

    total_monetary = float(df["monetary"].sum())
    total_hist_rev = float(df["historical_revenue"].sum())
    high_monetary = float(high["monetary"].sum())
    med_monetary = float(med["monetary"].sum())
    low_monetary = float(low["monetary"].sum())
    at_risk_monetary = high_monetary + med_monetary

    return {
        "total_customers": len(df),
        "high_risk_customers": len(high),
        "medium_risk_customers": len(med),
        "low_risk_customers": len(low),
        "at_risk_customers": len(at_risk),
        "high_value_at_risk_customers": len(hv_at_risk),
        "total_monetary_365d": total_monetary,
        "total_historical_revenue_pre_cutoff": total_hist_rev,
        "high_risk_monetary": high_monetary,
        "medium_risk_monetary": med_monetary,
        "low_risk_monetary": low_monetary,
        "revenue_at_risk_365d": at_risk_monetary,
        "revenue_at_risk_share": (at_risk_monetary / total_monetary) if total_monetary else 0.0,
        "high_risk_share_of_monetary": (high_monetary / total_monetary) if total_monetary else 0.0,
        "high_value_at_risk_monetary": float(hv_at_risk["monetary"].sum()),
        "avg_monetary": float(df["monetary"].mean()) if len(df) else 0.0,
        "median_monetary": float(df["monetary"].median()) if len(df) else 0.0,
        "predicted_churn_rate": float(df["ml_probability"].mean()) if len(df) else 0.0,
        "actual_churn_rate": float(df["churn"].mean()) if len(df) else 0.0,
        "positive_ev_opportunities": int((df["expected_value"] > 0).sum()),
        "total_last90_spend": float(df["last90_spend"].sum()),
        "value_threshold": float(df["value_threshold"].iloc[0]) if len(df) else 0.0,
    }


def compute_scenario_roi(
    *,
    selected_customers: int,
    avg_customer_value: float,
    response_rate: float,
    retention_success_rate: float,
    cost_per_customer: float,
    gross_margin: float = 1.0,
) -> dict[str, Any]:
    """Scenario-based ROI estimate. Returns roi_pct=None when campaign_cost == 0."""
    n = max(0, int(selected_customers))
    val = max(0.0, float(avg_customer_value))
    resp = np.clip(float(response_rate), 0.0, 1.0)
    succ = np.clip(float(retention_success_rate), 0.0, 1.0)
    cost_each = max(0.0, float(cost_per_customer))
    margin = np.clip(float(gross_margin), 0.0, 1.0)

    engaged = n * resp
    retained = engaged * succ
    rev_preserved = retained * val
    benefit = rev_preserved * margin
    total_cost = n * cost_each
    net_benefit = benefit - total_cost
    roi_pct = ((benefit - total_cost) / total_cost) * 100.0 if total_cost > 0 else None

    return {
        "selected_customers": n,
        "avg_customer_value": val,
        "response_rate": float(resp),
        "retention_success_rate": float(succ),
        "cost_per_customer": cost_each,
        "gross_margin": float(margin),
        "estimated_engaged_customers": float(engaged),
        "estimated_retained_customers": float(retained),
        "estimated_revenue_preserved": float(rev_preserved),
        "estimated_benefit": float(benefit),
        "estimated_campaign_cost": float(total_cost),
        "estimated_net_benefit": float(net_benefit),
        "estimated_roi_pct": roi_pct,
    }


def compute_policy_comparison(
    customers: pd.DataFrame,
    *,
    cost: float = DEFAULT_COST,
    save_rate: float = DEFAULT_SAVE_RATE,
    margin: float = DEFAULT_MARGIN,
    budget_pct: float = DEFAULT_BUDGET_PCT,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Reproduce src/retention_strategy.py policy evaluation identically."""
    df = customers.copy()
    df["expected_value"] = df["ml_probability"] * save_rate * margin * df["last90_spend"] - cost
    df["actual_value"] = df["churn"] * save_rate * margin * df["last90_spend"] - cost

    budget = max(1, int(len(df) * budget_pct)) if len(df) else 0
    policies = {
        "Heuristic": "last90_spend",
        "Churn Only": "ml_probability",
        "Expected Value": "expected_value",
    }
    rows = []
    selected: dict[str, pd.DataFrame] = {}
    for name, col in policies.items():
        ranked = df.sort_values(col, ascending=False)
        if name == "Expected Value":
            ranked = ranked[ranked[col] > 0]
        group = ranked.head(budget).copy()
        selected[name] = group
        rows.append(
            {
                "Policy": name,
                "Customers Targeted": len(group),
                "Expected Net Profit": float(group["expected_value"].sum()),
                "Simulated Net Profit": float(group["actual_value"].sum()),
                "Average Predicted Churn": float(group["ml_probability"].mean()) if len(group) else 0.0,
                "Campaign Cost": float(len(group) * cost),
            }
        )
    return pd.DataFrame(rows), selected


def compute_monthly_activity(transactions: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly active customers, orders, and revenue across the clean dataset."""
    tx = transactions.copy()
    tx["month"] = tx["invoicedate"].dt.to_period("M").astype(str)
    monthly = (
        tx.groupby("month", as_index=False)
        .agg(
            active_customers=("customer_id", "nunique"),
            orders=("invoice", "nunique"),
            revenue=("revenue", "sum"),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    monthly["period_type"] = np.where(
        monthly["month"] < EVAL_CUTOFF.strftime("%Y-%m"),
        "Pre-cutoff (observation)",
        "Post-cutoff (reference only)",
    )
    return monthly


def generate_executive_insights(df: pd.DataFrame, rev_metrics: dict[str, Any]) -> list[dict[str, str]]:
    """Generate dynamic, calculation-backed insights with no hardcoded stats."""
    insights: list[dict[str, str]] = []
    total_n = rev_metrics["total_customers"]
    if total_n == 0:
        return [
            {
                "title": "No customers in current filter",
                "detail": "Broaden your filter selections to view segment insights.",
                "tone": "info",
            }
        ]

    high_n = rev_metrics["high_risk_customers"]
    high_share = high_n / total_n
    high_rev_share = rev_metrics["high_risk_share_of_monetary"]
    hv_at_risk = rev_metrics["high_value_at_risk_customers"]
    hv_at_risk_rev = rev_metrics["high_value_at_risk_monetary"]
    ev_n = rev_metrics["positive_ev_opportunities"]

    insights.append(
        {
            "title": f"High-risk concentration: {high_n:,} customers ({high_share:.1%} of base)",
            "detail": (
                f"Customers in the High Risk tier account for ${rev_metrics['high_risk_monetary']:,.0f} "
                f"({high_rev_share:.1%}) of evaluated 365-day historical spend. "
                "Note: historical spend measures exposure, not guaranteed lost future revenue."
            ),
            "tone": "warning" if high_rev_share >= 0.25 else "info",
        }
    )

    if hv_at_risk > 0:
        insights.append(
            {
                "title": f"Priority outreach pool: {hv_at_risk:,} high-value customers at risk",
                "detail": (
                    f"High- and Medium-risk customers above the value threshold (${rev_metrics['value_threshold']:,.0f} "
                    f"365-day spend) represent ${hv_at_risk_rev:,.0f} in historical spend. "
                    "Focusing personalized outreach here avoids wasting budget on low-value churners."
                ),
                "tone": "info",
            }
        )

    med_churn = rev_metrics["predicted_churn_rate"]
    act_churn = rev_metrics["actual_churn_rate"]
    insights.append(
        {
            "title": f"Model calibration check: {med_churn:.1%} avg predicted vs {act_churn:.1%} actual churn",
            "detail": (
                f"On the June 2011 out-of-time evaluation cohort ({total_n:,} customers), "
                f"average predicted churn probability tracks the observed 90-day churn rate within "
                f"{abs(med_churn - act_churn) * 100:.1f} percentage points."
            ),
            "tone": "success" if abs(med_churn - act_churn) <= 0.03 else "info",
        }
    )

    insights.append(
        {
            "title": f"Expected-value targeting flags {ev_n:,} positive-EV candidates",
            "detail": (
                "Under the baseline pipeline assumptions (25% save rate, 30% gross margin, $15 offer cost), "
                f"{ev_n:,} customers generate positive expected net profit—far fewer than targeting every high-churn customer."
            ),
            "tone": "success",
        }
    )
    return insights


def compute_model_diagnostics(
    raw: dict[str, pd.DataFrame],
    *,
    cls_threshold: float = 0.50,
) -> dict[str, Any]:
    """Reproduce src/model_training.py verbatim for diagnostics without altering src/."""
    b1 = raw["backtest_1"].copy()
    b2 = raw["backtest_2"].copy()
    pred = raw["predictions"].copy()

    x_train = np.log1p(b1[MODEL_FEATURES].clip(lower=0)).replace([np.inf, -np.inf], np.nan).fillna(0)
    x_test = np.log1p(b2[MODEL_FEATURES].clip(lower=0)).replace([np.inf, -np.inf], np.nan).fillna(0)
    y_train = b1["churn"].astype(int).values
    y_test = b2["churn"].astype(int).values

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(C=1.0, max_iter=1000)),
        ])
        pipeline.fit(x_train, y_train)

    ml_prob = pipeline.predict_proba(x_test)[:, 1]
    base_prob = np.clip(b2["recency"].values / 180.0, 0.01, 0.99)
    max_diff = float(np.max(np.abs(ml_prob - pred["ml_probability"].values)))

    def _eval_model(name: str, probs: np.ndarray) -> dict[str, Any]:
        y_hat = (probs >= cls_threshold).astype(int)
        return {
            "Model": name,
            "ROC-AUC": float(roc_auc_score(y_test, probs)),
            "PR-AUC": float(average_precision_score(y_test, probs)),
            "Brier Score": float(brier_score_loss(y_test, probs)),
            "Accuracy": float(accuracy_score(y_test, y_hat)),
            "Precision": float(precision_score(y_test, y_hat, zero_division=0)),
            "Recall": float(recall_score(y_test, y_hat, zero_division=0)),
            "F1-Score": float(f1_score(y_test, y_hat, zero_division=0)),
        }

    metrics_df = pd.DataFrame([
        _eval_model("Recency Baseline", base_prob),
        _eval_model("Logistic Regression", ml_prob),
    ])

    cm = confusion_matrix(y_test, (ml_prob >= cls_threshold).astype(int))
    cm_base = confusion_matrix(y_test, (base_prob >= cls_threshold).astype(int))

    # ROC points (downsampled to <= 120 points for fast responsive chart rendering)
    def _downsample(x: np.ndarray, y: np.ndarray, max_pts: int = 120) -> pd.DataFrame:
        if len(x) <= max_pts:
            return pd.DataFrame({"x": x, "y": y})
        idx = np.linspace(0, len(x) - 1, max_pts).astype(int)
        return pd.DataFrame({"x": x[idx], "y": y[idx]})

    fpr_ml, tpr_ml, _ = roc_curve(y_test, ml_prob)
    fpr_b, tpr_b, _ = roc_curve(y_test, base_prob)
    prec_ml, rec_ml, _ = precision_recall_curve(y_test, ml_prob)
    prec_b, rec_b, _ = precision_recall_curve(y_test, base_prob)

    cal_ml_act, cal_ml_pred = calibration_curve(y_test, ml_prob, n_bins=10, strategy="quantile")
    cal_b_act, cal_b_pred = calibration_curve(y_test, base_prob, n_bins=10, strategy="quantile")

    lr_step = pipeline.named_steps["lr"]
    coefs = pd.DataFrame(
        {
            "feature": MODEL_FEATURES,
            "feature_label": [FEATURE_LABELS[f] for f in MODEL_FEATURES],
            "coefficient": lr_step.coef_[0],
            "abs_coefficient": np.abs(lr_step.coef_[0]),
            "direction": np.where(
                lr_step.coef_[0] >= 0,
                "Higher churn odds",
                "Lower churn odds",
            ),
        }
    ).sort_values("abs_coefficient", ascending=True)

    return {
        "metrics_table": metrics_df,
        "cls_threshold": cls_threshold,
        "max_prob_diff": max_diff,
        "intercept": float(lr_step.intercept_[0]),
        "confusion_matrix_ml": cm,
        "confusion_matrix_base": cm_base,
        "roc_ml": _downsample(fpr_ml, tpr_ml).rename(columns={"x": "fpr", "y": "tpr"}),
        "roc_base": _downsample(fpr_b, tpr_b).rename(columns={"x": "fpr", "y": "tpr"}),
        "pr_ml": _downsample(rec_ml[::-1], prec_ml[::-1]).rename(columns={"x": "recall", "y": "precision"}),
        "pr_base": _downsample(rec_b[::-1], prec_b[::-1]).rename(columns={"x": "recall", "y": "precision"}),
        "calibration_ml": pd.DataFrame({"predicted": cal_ml_pred, "actual": cal_ml_act}),
        "calibration_base": pd.DataFrame({"predicted": cal_b_pred, "actual": cal_b_act}),
        "coefficients": coefs,
        "base_churn_rate": float(y_test.mean()),
    }


def compute_backtest_summary(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare March 2011 (training snapshot) and June 2011 (evaluation snapshot)."""
    b1 = raw["backtest_1"].copy()
    b2 = raw["backtest_2"].copy()
    pred = raw["predictions"].copy()

    base_b1 = np.clip(b1["recency"].values / 180.0, 0.01, 0.99)
    base_b2 = pred["baseline_probability"].values
    ml_b2 = pred["ml_probability"].values

    rows = [
        {
            "Backtest": "March 2011",
            "Role": "Training snapshot",
            "Cutoff": "2011-03-01",
            "Window End": "2011-05-30",
            "Customers": len(b1),
            "Churned": int(b1["churn"].sum()),
            "Retained": int((b1["churn"] == 0).sum()),
            "Actual Churn Rate": float(b1["churn"].mean()),
            "Predicted Churn (ML)": None,
            "Baseline ROC-AUC": float(roc_auc_score(b1["churn"], base_b1)),
            "Baseline PR-AUC": float(average_precision_score(b1["churn"], base_b1)),
            "Baseline Brier": float(brier_score_loss(b1["churn"], base_b1)),
            "ML ROC-AUC": None,
            "ML PR-AUC": None,
            "ML Brier": None,
            "Total 365d Monetary": float(b1["monetary"].sum()),
            "Median Recency (days)": float(b1["recency"].median()),
            "Median Frequency": float(b1["frequency"].median()),
        },
        {
            "Backtest": "June 2011",
            "Role": "Out-of-time evaluation",
            "Cutoff": "2011-06-01",
            "Window End": "2011-08-30",
            "Customers": len(b2),
            "Churned": int(b2["churn"].sum()),
            "Retained": int((b2["churn"] == 0).sum()),
            "Actual Churn Rate": float(b2["churn"].mean()),
            "Predicted Churn (ML)": float(ml_b2.mean()),
            "Baseline ROC-AUC": float(roc_auc_score(b2["churn"], base_b2)),
            "Baseline PR-AUC": float(average_precision_score(b2["churn"], base_b2)),
            "Baseline Brier": float(brier_score_loss(b2["churn"], base_b2)),
            "ML ROC-AUC": float(roc_auc_score(b2["churn"], ml_b2)),
            "ML PR-AUC": float(average_precision_score(b2["churn"], ml_b2)),
            "ML Brier": float(brier_score_loss(b2["churn"], ml_b2)),
            "Total 365d Monetary": float(b2["monetary"].sum()),
            "Median Recency (days)": float(b2["recency"].median()),
            "Median Frequency": float(b2["frequency"].median()),
        },
    ]
    return pd.DataFrame(rows)


def build_reports(
    enriched: pd.DataFrame,
    raw: dict[str, pd.DataFrame],
    diagnostics: dict[str, Any],
    scenario: dict[str, Any],
    *,
    high_threshold: float,
    medium_threshold: float,
    value_quantile: float,
    report_date: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Build the 6 standardized, export-ready PRD report tables."""
    rep_date = report_date or date.today().isoformat()
    rev = compute_revenue_metrics(enriched)
    risk_sum = compute_risk_summary(enriched)
    bt_sum = compute_backtest_summary(raw)
    insights = generate_executive_insights(enriched, rev)

    # 1. Executive Business Report
    exec_rows = [
        ("Reporting Date", rep_date, "Report metadata"),
        ("Evaluation Cutoff", "2011-06-01", "Historical snapshot cutoff"),
        ("Forward Churn Window", "2011-06-01 to 2011-08-30 (90 days)", "Churn label definition"),
        ("Risk Thresholds", f"High >= {high_threshold:.2f}, Medium >= {medium_threshold:.2f}", "Configurable operational cutoff"),
        ("High Value Threshold", f"Top {int((1 - value_quantile) * 100)}% (>= {rev['value_threshold']:.2f})", "365-day monetary quantile"),
        ("Total Customers Evaluated", rev["total_customers"], "Actual evaluation cohort"),
        ("High Risk Customers", rev["high_risk_customers"], "Model-classified"),
        ("Medium Risk Customers", rev["medium_risk_customers"], "Model-classified"),
        ("Low Risk Customers", rev["low_risk_customers"], "Model-classified"),
        ("Predicted Churn Rate (Mean Prob)", rev["predicted_churn_rate"], "Model prediction"),
        ("Actual Churn Rate (June 2011)", rev["actual_churn_rate"], "Observed historical outcome"),
        ("Total 365d Monetary Value", rev["total_monetary_365d"], "Historical spend (observation window)"),
        ("High Risk Monetary Exposure", rev["high_risk_monetary"], "Historical spend, not guaranteed loss"),
        ("Medium Risk Monetary Exposure", rev["medium_risk_monetary"], "Historical spend, not guaranteed loss"),
        ("Total Revenue at Risk (High+Med)", rev["revenue_at_risk_365d"], "Historical spend, not guaranteed loss"),
        ("High Value Customers at Risk", rev["high_value_at_risk_customers"], "Priority retention pool"),
        ("Positive EV Opportunities (Baseline)", rev["positive_ev_opportunities"], "25% save rate, 30% margin, $15 cost"),
    ]
    for i, ins in enumerate(insights, 1):
        exec_rows.append((f"Observation {i}", ins["title"], ins["detail"]))
    exec_report = pd.DataFrame(exec_rows, columns=["metric", "value", "notes"])

    # 2. Customer Risk Report
    customer_report = (
        enriched[
            [
                "customer_id",
                "ml_probability",
                "baseline_probability",
                "risk_category",
                "value_tier",
                "customer_segment",
                "recency",
                "frequency",
                "monetary",
                "avg_order",
                "last90_spend",
                "historical_revenue",
                "total_qty",
                "tenure_days",
                "country",
                "churn",
                "recommended_action",
            ]
        ]
        .rename(
            columns={
                "ml_probability": "churn_probability",
                "monetary": "monetary_365d",
                "avg_order": "avg_order_value",
                "churn": "actual_churn_label",
            }
        )
        .sort_values("churn_probability", ascending=False)
        .reset_index(drop=True)
    )
    customer_report["report_date"] = rep_date

    # 3. Retention Campaign Report
    campaign_report = (
        enriched[
            [
                "customer_id",
                "risk_category",
                "value_tier",
                "customer_segment",
                "monetary",
                "last90_spend",
                "ml_probability",
                "priority_score",
                "recommended_action",
                "est_campaign_cost",
                "expected_value",
            ]
        ]
        .rename(
            columns={
                "monetary": "monetary_365d",
                "ml_probability": "churn_probability",
                "expected_value": "baseline_expected_value",
            }
        )
        .sort_values("priority_score", ascending=False)
        .reset_index(drop=True)
    )
    campaign_report["report_date"] = rep_date

    # 4. Model Performance Report
    metrics_tbl = diagnostics["metrics_table"].copy()
    metrics_tbl["evaluation_cutoff"] = "2011-06-01"
    metrics_tbl["classification_threshold"] = diagnostics["cls_threshold"]
    metrics_tbl["max_diff_vs_saved_predictions"] = diagnostics["max_prob_diff"]
    metrics_tbl["report_date"] = rep_date
    # Append compact backtest rows with aligned columns
    bt_extra = bt_sum[
        ["Backtest", "Role", "Customers", "Actual Churn Rate", "ML ROC-AUC", "ML PR-AUC", "ML Brier"]
    ].rename(
        columns={
            "Backtest": "Model",
            "ML ROC-AUC": "ROC-AUC",
            "ML PR-AUC": "PR-AUC",
            "ML Brier": "Brier Score",
        }
    )
    bt_extra["Model"] = "Backtest: " + bt_extra["Model"] + " (" + bt_extra["Role"] + ")"
    bt_extra = bt_extra.drop(columns=["Role"])
    model_report = pd.concat([metrics_tbl, bt_extra], ignore_index=True)

    # 5. Revenue Intelligence Report
    rev_report = risk_sum.copy()
    rev_report["report_date"] = rep_date
    rev_report["scenario_selected_customers"] = scenario["selected_customers"]
    rev_report["scenario_response_rate"] = scenario["response_rate"]
    rev_report["scenario_retention_success_rate"] = scenario["retention_success_rate"]
    rev_report["scenario_cost_per_customer"] = scenario["cost_per_customer"]
    rev_report["scenario_gross_margin"] = scenario["gross_margin"]
    rev_report["scenario_est_retained"] = scenario["estimated_retained_customers"]
    rev_report["scenario_est_revenue_preserved"] = scenario["estimated_revenue_preserved"]
    rev_report["scenario_est_benefit"] = scenario["estimated_benefit"]
    rev_report["scenario_est_campaign_cost"] = scenario["estimated_campaign_cost"]
    rev_report["scenario_est_net_benefit"] = scenario["estimated_net_benefit"]
    rev_report["scenario_est_roi_pct"] = (
        scenario["estimated_roi_pct"] if scenario["estimated_roi_pct"] is not None else np.nan
    )
    rev_report["disclaimer"] = "Scenario-based estimate; not actual or guaranteed outcome."

    # 6. Data Quality Report
    dq_report = raw["data_quality"].copy()
    dq_report["report_date"] = rep_date

    return {
        "executive_business_report": exec_report,
        "customer_risk_report": customer_report,
        "retention_campaign_report": campaign_report,
        "model_performance_report": model_report,
        "revenue_intelligence_report": rev_report,
        "data_quality_report": dq_report,
    }


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize dataframe to UTF-8 CSV without index column."""
    return df.to_csv(index=False).encode("utf-8")


def build_excel_workbook(
    reports: dict[str, pd.DataFrame],
    *,
    high_threshold: float,
    medium_threshold: float,
    value_quantile: float,
    report_date: str | None = None,
) -> bytes:
    """Create a multi-sheet Excel workbook with openpyxl."""
    rep_date = report_date or date.today().isoformat()
    sheet_map = {
        "Executive Summary": reports["executive_business_report"],
        "Customer Risk": reports["customer_risk_report"],
        "Retention Campaign": reports["retention_campaign_report"],
        "Model Performance": reports["model_performance_report"],
        "Revenue Intelligence": reports["revenue_intelligence_report"],
        "Data Quality": reports["data_quality_report"],
    }
    assumptions = pd.DataFrame(
        [
            ("Report Date", rep_date),
            ("Dataset", "Online Retail II (historical transactions, 2009-12-01 to 2011-12-09)"),
            ("Churn Definition", "No valid positive purchase in the 90 days after cutoff, active in prior 365 days"),
            ("Training Cutoff", "2011-03-01 (4,276 customers, 63.21% churn)"),
            ("Evaluation Cutoff", "2011-06-01 (4,338 customers, 63.42% churn)"),
            ("Risk Thresholds", f"High Risk >= {high_threshold:.2f}, Medium Risk >= {medium_threshold:.2f}, Low Risk < {medium_threshold:.2f}"),
            ("Value Segmentation", f"High Value >= {value_quantile:.0%} quantile of 365-day monetary value"),
            ("Baseline Strategy Assumptions", "Save rate: 25%, Gross margin: 30%, Offer cost: $15, Budget cap: 20% (867 customers)"),
            ("Currency Note", "Raw Online Retail II has no currency symbol; UI retains $ formatting from existing pipeline"),
            ("Transparency Note", "Revenue at risk reflects historical spend, not guaranteed future loss. Scenario ROI is an estimate."),
        ],
        columns=["item", "details"],
    )
    sheet_map["Assumptions & Notes"] = assumptions

    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for sheet_name, df in sheet_map.items():
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
            ws = writer.sheets[sheet_name[:31]]
            for col_cells in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col_cells[:50])
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(max_len + 2, 12), 48)
    buf.seek(0)
    return buf.getvalue()
