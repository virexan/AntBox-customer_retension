"""Focused Apache ECharts 6.1 option builders for AntBox Retention Intelligence v2.0."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics import FEATURE_LABELS, MODEL_FEATURES


def policy_profit_option(policy_df: pd.DataFrame) -> dict:
    """Grouped bar chart comparing expected vs simulated realized net profit."""
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0},
        "grid": {"left": 68, "right": 20, "top": 40, "bottom": 38},
        "dataset": {
            "source": policy_df[
                ["Policy Code", "Expected net profit (£)", "Simulated net profit (£)"]
            ]
        },
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "name": "£", "axisLabel": {"formatter": "compact"}},
        "series": [
            {"name": "Expected net profit (£)", "type": "bar", "barMaxWidth": 42, "itemStyle": {"color": "#4F46E5"}},
            {"name": "Simulated net profit (£)", "type": "bar", "barMaxWidth": 42, "itemStyle": {"color": "#0F9D8A"}},
        ],
    }


def policy_spend_vs_budget_option(policy_df: pd.DataFrame, budget_gbp: float) -> dict:
    """Bar chart of campaign spend per policy with horizontal budget limit line."""
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 68, "right": 26, "top": 36, "bottom": 38},
        "xAxis": {"type": "category", "data": policy_df["Policy Code"].tolist()},
        "yAxis": {
            "type": "value",
            "name": "£",
            "max": max(float(budget_gbp) * 1.15, float(policy_df["Campaign spend (£)"].max()) * 1.15, 100.0),
            "axisLabel": {"formatter": "compact"},
        },
        "series": [
            {
                "name": "Campaign spend (£)",
                "type": "bar",
                "barMaxWidth": 46,
                "data": [round(float(v), 2) for v in policy_df["Campaign spend (£)"]],
                "itemStyle": {"color": "#2563EB"},
                "markLine": {
                    "symbol": "none",
                    "lineStyle": {"type": "dashed", "color": "#DC2626", "width": 2},
                    "label": {"formatter": f"Budget £{budget_gbp:,.0f}", "position": "insideEndTop"},
                    "data": [{"yAxis": round(float(budget_gbp), 2)}],
                },
            }
        ],
    }


def policy_saves_option(policy_df: pd.DataFrame) -> dict:
    """Expected saves vs retrospective simulated saves comparison."""
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0},
        "grid": {"left": 58, "right": 20, "top": 40, "bottom": 38},
        "dataset": {"source": policy_df[["Policy Code", "Expected saves", "Simulated saves"]]},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "name": "Customers"},
        "series": [
            {"name": "Expected saves", "type": "bar", "barMaxWidth": 40, "itemStyle": {"color": "#4F46E5"}},
            {"name": "Simulated saves (retro.)", "type": "bar", "barMaxWidth": 40, "itemStyle": {"color": "#16A34A"}},
        ],
    }


def breakeven_heatmap_option(
    save_rates: list[float],
    margins: list[float],
    z_data: list[list[float]],
) -> dict:
    """Diverging heatmap showing profitable (>0), break-even (~0), and unprofitable (<0) regions."""
    vals = [d[2] for d in z_data]
    abs_max = max(abs(min(vals)), abs(max(vals)), 1.0)
    return {
        "tooltip": {"position": "top"},
        "grid": {"left": 68, "right": 76, "top": 18, "bottom": 52},
        "xAxis": {
            "type": "category",
            "data": [f"{int(round(s * 100))}%" for s in save_rates],
            "name": "Retention save rate",
            "nameLocation": "middle",
            "nameGap": 30,
        },
        "yAxis": {
            "type": "category",
            "data": [f"{int(round(m * 100))}%" for m in margins],
            "name": "Profit margin",
        },
        "visualMap": {
            "min": round(-abs_max, 0),
            "max": round(abs_max, 0),
            "calculable": True,
            "orient": "vertical",
            "right": 0,
            "top": "center",
            "inRange": {"color": ["#DC2626", "#F9FAFB", "#16A34A"]},
        },
        "series": [
            {
                "name": "Expected net profit (£)",
                "type": "heatmap",
                "data": [[x, y, round(v, 0)] for x, y, v in z_data],
                "label": {"show": True, "fontSize": 10},
            }
        ],
    }


def customer_shap_waterfall_option(shap_df: pd.DataFrame) -> dict:
    """Horizontal bar chart of exact individual log-odds SHAP contributions."""
    data = [
        {
            "value": round(float(r.shap_value), 4),
            "itemStyle": {"color": "#DC2626" if r.shap_value >= 0 else "#16A34A"},
        }
        for r in shap_df.itertuples()
    ]
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 180, "right": 28, "top": 18, "bottom": 42},
        "xAxis": {
            "type": "value",
            "name": "SHAP contribution (log-odds)",
            "nameLocation": "middle",
            "nameGap": 26,
        },
        "yAxis": {"type": "category", "data": shap_df["label"].tolist()},
        "series": [{"name": "SHAP value", "type": "bar", "barMaxWidth": 28, "data": data}],
    }


def calibration_30bin_option(cal_bins: pd.DataFrame) -> dict:
    """30-bin reliability diagram comparing Raw, Platt, and Isotonic calibration."""
    series = []
    colors = {
        "Raw Logistic Regression": "#4F46E5",
        "Platt Calibrated (fit on Train OOF)": "#0F9D8A",
        "Isotonic Calibrated (fit on Train OOF)": "#D97706",
    }
    for s_name, grp in cal_bins.groupby("series"):
        pts = [
            [round(float(r.mean_predicted), 4), round(float(r.observed_rate), 4)]
            for r in grp.sort_values("bin_id").itertuples()
        ]
        series.append(
            {
                "name": s_name,
                "type": "line",
                "symbolSize": 6,
                "data": pts,
                "itemStyle": {"color": colors.get(s_name, "#2563EB")},
            }
        )
    series.append(
        {
            "name": "Perfect calibration",
            "type": "line",
            "showSymbol": False,
            "lineStyle": {"type": "dashed", "color": "#9CA3AF", "width": 1.5},
            "data": [[0, 0], [1, 1]],
        }
    )
    return {
        "tooltip": {"trigger": "item"},
        "legend": {"top": 0},
        "grid": {"left": 58, "right": 24, "top": 42, "bottom": 46},
        "xAxis": {"type": "value", "name": "Mean predicted probability", "nameLocation": "middle", "nameGap": 26, "min": 0, "max": 1},
        "yAxis": {"type": "value", "name": "Observed churn rate", "min": 0, "max": 1},
        "series": series,
    }


def drift_distribution_option(dist_df: pd.DataFrame, base_label: str, comp_label: str) -> dict:
    """Side-by-side empirical share comparison across log-spaced bins."""
    d = dist_df.sort_values("bin_order")
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0},
        "grid": {"left": 58, "right": 20, "top": 38, "bottom": 58},
        "xAxis": {
            "type": "category",
            "data": d["bin_label"].tolist(),
            "axisLabel": {"rotate": 30, "fontSize": 10},
        },
        "yAxis": {"type": "value", "name": "Share", "axisLabel": {"formatter": "percent"}},
        "series": [
            {"name": base_label, "type": "bar", "data": [round(float(v), 4) for v in d["base_share"]], "itemStyle": {"color": "#4F46E5"}},
            {"name": comp_label, "type": "bar", "data": [round(float(v), 4) for v in d["comp_share"]], "itemStyle": {"color": "#D97706"}},
        ],
    }


def global_shap_importance_option(eval_df: pd.DataFrame) -> dict:
    """Mean absolute SHAP value per feature across the entire evaluation population."""
    rows = []
    for f in MODEL_FEATURES:
        rows.append(
            {
                "label": FEATURE_LABELS[f],
                "mean_abs_shap": float(np.abs(eval_df[f"shap_{f}"]).mean()),
            }
        )
    imp = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=True)
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 180, "right": 28, "top": 18, "bottom": 42},
        "xAxis": {"type": "value", "name": "Mean |SHAP| (log-odds)", "nameLocation": "middle", "nameGap": 26},
        "yAxis": {"type": "category", "data": imp["label"].tolist()},
        "series": [
            {
                "name": "Mean |SHAP|",
                "type": "bar",
                "barMaxWidth": 26,
                "data": [round(float(v), 4) for v in imp["mean_abs_shap"]],
                "itemStyle": {"color": "#4F46E5"},
            }
        ],
    }


def build_shap_beeswarm_figure(eval_df: pd.DataFrame, *, sample_size: int = 1200):
    """Render a clean SHAP beeswarm plot (log-odds) with exact feature labels and colorbar."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    sample = eval_df.sample(n=min(sample_size, len(eval_df)), random_state=42).copy()

    means = {f: float(np.abs(eval_df[f"shap_{f}"]).mean()) for f in MODEL_FEATURES}
    ordered = sorted(MODEL_FEATURES, key=lambda f: means[f])
    y_labels = [FEATURE_LABELS[f] for f in ordered]

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    scatter_handle = None
    for y_idx, feat in enumerate(ordered):
        sv = sample[f"shap_{feat}"].to_numpy(dtype=float)
        fv_pct = sample[feat].rank(pct=True).to_numpy(dtype=float)
        jitter = rng.uniform(-0.26, 0.26, size=len(sample))
        scatter_handle = ax.scatter(
            sv,
            y_idx + jitter,
            c=fv_pct,
            cmap="coolwarm",
            vmin=0.0,
            vmax=1.0,
            s=11,
            alpha=0.68,
            linewidths=0,
        )

    ax.axvline(0.0, color="#6B7280", linestyle="--", linewidth=1.0, zorder=0)
    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels(y_labels, fontsize=9.5)
    ax.set_xlabel("SHAP value (impact on churn log-odds)", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.6, alpha=0.7)

    if scatter_handle is not None:
        cbar = fig.colorbar(scatter_handle, ax=ax, pad=0.02, aspect=26)
        cbar.set_ticks([0.0, 0.5, 1.0])
        cbar.set_ticklabels(["Low", "Mid", "High"])
        cbar.set_label("Feature value percentile", fontsize=8.5)
        cbar.outline.set_visible(False)

    fig.tight_layout()
    return fig


def spend_actual_vs_pred_option(eval_df: pd.DataFrame) -> dict:
    """Actual vs predicted next-90d spend for retained June 2011 customers."""
    ret = eval_df[(eval_df["churn"] == 0) & (eval_df["future_90d_spend"] > 0)].copy()
    ws = ret[ret["segment_channel"] == "Wholesale"]
    rt = ret[ret["segment_channel"] == "Retail"]

    def _pts(d: pd.DataFrame) -> list[list[float]]:
        return [
            [round(float(a), 2), round(float(p), 2)]
            for a, p in zip(d["future_90d_spend"].clip(lower=1.0), d["pred_next90_spend"].clip(lower=1.0))
        ]

    return {
        "tooltip": {"trigger": "item"},
        "legend": {"top": 0},
        "grid": {"left": 68, "right": 24, "top": 38, "bottom": 46},
        "xAxis": {"type": "log", "name": "Actual next-90d spend (£)", "nameLocation": "middle", "nameGap": 26, "axisLabel": {"formatter": "compact"}},
        "yAxis": {"type": "log", "name": "Predicted (£)", "axisLabel": {"formatter": "compact"}},
        "series": [
            {"name": "Retail (retained)", "type": "scatter", "symbolSize": 6, "itemStyle": {"color": "#4F46E5", "opacity": 0.55}, "data": _pts(rt)},
            {"name": "Wholesale (retained)", "type": "scatter", "symbolSize": 8, "itemStyle": {"color": "#D97706", "opacity": 0.85}, "data": _pts(ws)},
        ],
    }
