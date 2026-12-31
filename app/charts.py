"""Reusable Apache ECharts 6.1 option builders for RETENSA.

Uses Streamlit's native st.echarts_chart with Arrow-serialized dataset.source
wherever supported, theme-aware defaults, and a consistent risk color palette.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics import RISK_COLORS, RISK_ORDER


def risk_donut_option(risk_summary: pd.DataFrame) -> dict:
    """Interactive donut chart of customer count by risk category."""
    data = [
        {
            "name": row.risk_category,
            "value": int(row.customers),
            "itemStyle": {"color": RISK_COLORS[row.risk_category]},
        }
        for row in risk_summary.itertuples()
    ]
    return {
        "tooltip": {
            "trigger": "item",
            "formatter": "{b}: {c} customers ({d}%)",
        },
        "legend": {
            "bottom": 0,
            "icon": "circle",
        },
        "series": [
            {
                "name": "Risk segment",
                "type": "pie",
                "radius": ["52%", "76%"],
                "center": ["50%", "44%"],
                "avoidLabelOverlap": True,
                "label": {
                    "show": True,
                    "formatter": "{d}%",
                },
                "data": data,
            }
        ],
    }


def retention_vs_churn_donut(retained: int, churned: int) -> dict:
    """Observed retention vs churn breakdown for the evaluated cohort."""
    return {
        "tooltip": {
            "trigger": "item",
            "formatter": "{b}: {c} customers ({d}%)",
        },
        "legend": {"bottom": 0, "icon": "circle"},
        "series": [
            {
                "name": "Outcome",
                "type": "pie",
                "radius": ["52%", "76%"],
                "center": ["50%", "44%"],
                "label": {"show": True, "formatter": "{d}%"},
                "data": [
                    {"name": "Churned (90d)", "value": int(churned), "itemStyle": {"color": "#DC2626"}},
                    {"name": "Retained (90d)", "value": int(retained), "itemStyle": {"color": "#16A34A"}},
                ],
            }
        ],
    }


def revenue_exposure_bar_option(risk_summary: pd.DataFrame) -> dict:
    """Horizontal bar chart of historical 365-day monetary exposure by risk."""
    ordered = risk_summary.set_index("risk_category").reindex(RISK_ORDER[::-1]).reset_index()
    data = [
        {
            "value": round(float(row.monetary_365d), 2),
            "itemStyle": {"color": RISK_COLORS[row.risk_category]},
        }
        for row in ordered.itertuples()
    ]
    return {
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "valueFormatter": "dollar",
        },
        "grid": {"left": 100, "right": 30, "top": 18, "bottom": 36},
        "xAxis": {
            "type": "value",
            "axisLabel": {"formatter": "compact"},
        },
        "yAxis": {
            "type": "category",
            "data": ordered["risk_category"].tolist(),
        },
        "series": [
            {
                "name": "365-day historical spend",
                "type": "bar",
                "barMaxWidth": 34,
                "data": data,
            }
        ],
    }


def monthly_activity_option(monthly: pd.DataFrame) -> dict:
    """Monthly active customers and revenue trend with cutoff annotation."""
    df = monthly.copy()
    df["month"] = df["month"].astype(str)
    cutoff_label = "2011-06"
    has_cutoff = cutoff_label in df["month"].values
    line_extra = {}
    if has_cutoff:
        line_extra["markLine"] = {
            "symbol": "none",
            "label": {"formatter": "Eval cutoff\n2011-06", "position": "insideEndTop"},
            "lineStyle": {"type": "dashed"},
            "data": [{"xAxis": cutoff_label}],
        }
    return {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 0},
        "grid": {"left": 56, "right": 60, "top": 42, "bottom": 58},
        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 8}],
        "dataset": {"source": df[["month", "revenue", "active_customers"]]},
        "xAxis": {"type": "category"},
        "yAxis": [
            {"type": "value", "name": "Revenue", "axisLabel": {"formatter": "compact"}},
            {"type": "value", "name": "Customers", "axisLabel": {"formatter": "compact"}},
        ],
        "series": [
            {
                "name": "Clean revenue",
                "type": "bar",
                "yAxisIndex": 0,
                "encode": {"x": "month", "y": "revenue"},
                "tooltip": {"valueFormatter": "dollar"},
                "itemStyle": {"opacity": 0.72},
                **line_extra,
            },
            {
                "name": "Active customers",
                "type": "line",
                "yAxisIndex": 1,
                "smooth": False,
                "showSymbol": False,
                "encode": {"x": "month", "y": "active_customers"},
                "tooltip": {"valueFormatter": "%,d"},
            },
        ],
    }


def value_vs_churn_scatter_option(df: pd.DataFrame, *, use_log_value: bool = True) -> dict:
    """Interactive scatter plot of customer value vs churn probability by risk."""
    plot_df = df[
        ["customer_id", "ml_probability", "monetary", "frequency", "risk_category"]
    ].copy()
    plot_df["monetary_plot"] = plot_df["monetary"].clip(lower=1.0) if use_log_value else plot_df["monetary"]
    plot_df["churn_pct"] = (plot_df["ml_probability"] * 100.0).round(2)

    datasets = [{"source": plot_df}]
    series = []
    for idx, cat in enumerate(RISK_ORDER, start=1):
        datasets.append(
            {
                "transform": {
                    "type": "filter",
                    "config": {"dimension": "risk_category", "=": cat},
                }
            }
        )
        series.append(
            {
                "name": cat,
                "type": "scatter",
                "datasetIndex": idx,
                "symbolSize": 7,
                "itemStyle": {"color": RISK_COLORS[cat], "opacity": 0.68},
                "encode": {
                    "x": "churn_pct",
                    "y": "monetary_plot",
                    "tooltip": ["customer_id", "churn_pct", "monetary", "frequency"],
                },
            }
        )
    return {
        "tooltip": {"trigger": "item"},
        "legend": {"top": 0},
        "grid": {"left": 68, "right": 24, "top": 38, "bottom": 46},
        "dataset": datasets,
        "xAxis": {
            "type": "value",
            "name": "Churn probability (%)",
            "nameLocation": "middle",
            "nameGap": 26,
            "min": 0,
            "max": 100,
        },
        "yAxis": {
            "type": "log" if use_log_value else "value",
            "name": "365d monetary",
            "axisLabel": {"formatter": "compact"},
        },
        "series": series,
    }


def segment_bubble_option(df: pd.DataFrame) -> dict:
    """Bubble chart aggregating customer segments (avg churn vs avg spend, size = count)."""
    seg = (
        df.groupby(["customer_segment", "risk_category"], as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_churn=("ml_probability", "mean"),
            avg_monetary=("monetary", "mean"),
            total_monetary=("monetary", "sum"),
        )
    )
    if seg.empty:
        return {"series": []}
    max_n = max(float(seg["customers"].max()), 1.0)
    data = [
        {
            "name": row.customer_segment,
            "value": [
                round(float(row.avg_churn) * 100, 1),
                round(float(row.avg_monetary), 0),
                int(row.customers),
                round(float(row.total_monetary), 0),
            ],
            "symbolSize": float(np.clip(np.sqrt(row.customers / max_n) * 64, 18, 66)),
            "itemStyle": {"color": RISK_COLORS[row.risk_category], "opacity": 0.8},
        }
        for row in seg.itertuples()
    ]
    return {
        "tooltip": {
            "trigger": "item",
            "formatter": "{b}",
        },
        "grid": {"left": 70, "right": 32, "top": 28, "bottom": 48},
        "xAxis": {
            "type": "value",
            "name": "Avg churn prob (%)",
            "nameLocation": "middle",
            "nameGap": 26,
            "min": 0,
            "max": 100,
        },
        "yAxis": {
            "type": "value",
            "name": "Avg 365d spend",
            "axisLabel": {"formatter": "compact"},
        },
        "series": [
            {
                "name": "Segments",
                "type": "scatter",
                "label": {
                    "show": True,
                    "formatter": "{b}",
                    "position": "top",
                    "fontSize": 11,
                },
                "data": data,
            }
        ],
    }


def policy_comparison_option(policy_df: pd.DataFrame) -> dict:
    """Grouped bar chart comparing Expected vs Simulated net profit by retention policy."""
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "dollar"},
        "legend": {"top": 0},
        "grid": {"left": 64, "right": 20, "top": 38, "bottom": 34},
        "dataset": {
            "source": policy_df[["Policy", "Expected Net Profit", "Simulated Net Profit"]]
        },
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
        "series": [
            {"name": "Expected net profit", "type": "bar", "barMaxWidth": 40},
            {"name": "Simulated net profit", "type": "bar", "barMaxWidth": 40},
        ],
    }


def scenario_breakdown_option(scenario: dict) -> dict:
    """Simple bar chart showing estimated campaign cost, benefit, and net benefit."""
    df = pd.DataFrame(
        {
            "Metric": ["Revenue preserved", "Margin-adj. benefit", "Campaign cost", "Net benefit"],
            "Amount": [
                round(scenario["estimated_revenue_preserved"], 2),
                round(scenario["estimated_benefit"], 2),
                round(scenario["estimated_campaign_cost"], 2),
                round(scenario["estimated_net_benefit"], 2),
            ],
        }
    )
    colors = ["#2563EB", "#4F46E5", "#D97706", "#16A34A" if scenario["estimated_net_benefit"] >= 0 else "#DC2626"]
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "dollar"},
        "grid": {"left": 66, "right": 20, "top": 20, "bottom": 36},
        "xAxis": {"type": "category", "data": df["Metric"].tolist()},
        "yAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
        "series": [
            {
                "name": "Scenario estimate",
                "type": "bar",
                "barMaxWidth": 46,
                "data": [
                    {"value": float(v), "itemStyle": {"color": c}}
                    for v, c in zip(df["Amount"], colors)
                ],
            }
        ],
    }


def model_metrics_grouped_option(metrics_df: pd.DataFrame) -> dict:
    """Grouped bar chart comparing Recency Baseline vs Logistic Regression."""
    cols = ["ROC-AUC", "PR-AUC", "Accuracy", "Precision", "Recall", "F1-Score", "Brier Score"]
    rows = []
    for col in cols:
        row = {"Metric": col}
        for _, mrow in metrics_df.iterrows():
            row[mrow["Model"]] = round(float(mrow[col]), 4)
        rows.append(row)
    plot_df = pd.DataFrame(rows)
    model_names = metrics_df["Model"].tolist()
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0},
        "grid": {"left": 48, "right": 20, "top": 38, "bottom": 36},
        "dataset": {"source": plot_df},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "min": 0, "max": 1},
        "series": [
            {"name": name, "type": "bar", "barMaxWidth": 28, "encode": {"x": "Metric", "y": name}}
            for name in model_names
        ],
    }


def confusion_matrix_option(cm: np.ndarray, title: str = "Logistic Regression") -> dict:
    """Interactive 2x2 heatmap for confusion matrix [[TN, FP], [FN, TP]]."""
    labels = ["Retained (0)", "Churned (1)"]
    # y=0 bottom ("Actual Churned"), y=1 top ("Actual Retained") for natural matrix layout
    data = [
        [0, 1, int(cm[0, 0])],
        [1, 1, int(cm[0, 1])],
        [0, 0, int(cm[1, 0])],
        [1, 0, int(cm[1, 1])],
    ]
    return {
        "tooltip": {"position": "top"},
        "grid": {"left": 96, "right": 24, "top": 24, "bottom": 48},
        "xAxis": {"type": "category", "data": labels, "name": "Predicted", "nameLocation": "middle", "nameGap": 28},
        "yAxis": {"type": "category", "data": ["Churned (1)", "Retained (0)"], "name": "Actual"},
        "visualMap": {
            "min": 0,
            "max": max(int(cm.max()), 1),
            "show": False,
            "inRange": {"color": ["#EEF2FF", "#4F46E5"]},
        },
        "series": [
            {
                "name": title,
                "type": "heatmap",
                "data": data,
                "label": {"show": True, "fontSize": 14, "fontWeight": "bold"},
            }
        ],
    }


def curve_comparison_option(
    df_ml: pd.DataFrame,
    df_base: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    x_name: str,
    y_name: str,
    diagonal: bool = False,
    baseline_h: float | None = None,
) -> dict:
    """Two-curve reliability / ROC / PR comparison chart."""
    ml_pts = [[round(float(r[0]), 4), round(float(r[1]), 4)] for r in df_ml[[x_col, y_col]].values]
    base_pts = [[round(float(r[0]), 4), round(float(r[1]), 4)] for r in df_base[[x_col, y_col]].values]
    series = [
        {"name": "Logistic Regression", "type": "line", "showSymbol": len(ml_pts) <= 15, "data": ml_pts},
        {"name": "Recency Baseline", "type": "line", "showSymbol": len(base_pts) <= 15, "data": base_pts},
    ]
    if diagonal:
        series.append(
            {
                "name": "Reference diagonal",
                "type": "line",
                "showSymbol": False,
                "lineStyle": {"type": "dashed", "width": 1.5, "color": "#9CA3AF"},
                "data": [[0, 0], [1, 1]],
            }
        )
    if baseline_h is not None:
        series.append(
            {
                "name": "No-skill prevalence",
                "type": "line",
                "showSymbol": False,
                "lineStyle": {"type": "dashed", "width": 1.5, "color": "#9CA3AF"},
                "data": [[0, round(baseline_h, 4)], [1, round(baseline_h, 4)]],
            }
        )
    return {
        "tooltip": {"trigger": "item"},
        "legend": {"top": 0},
        "grid": {"left": 56, "right": 24, "top": 38, "bottom": 46},
        "xAxis": {"type": "value", "name": x_name, "nameLocation": "middle", "nameGap": 26, "min": 0, "max": 1},
        "yAxis": {"type": "value", "name": y_name, "min": 0, "max": 1},
        "series": series,
    }


def feature_coefficients_option(coefs: pd.DataFrame) -> dict:
    """Horizontal diverging bar chart of standardized Logistic Regression coefficients."""
    data = [
        {
            "value": round(float(row.coefficient), 4),
            "itemStyle": {"color": "#DC2626" if row.coefficient >= 0 else "#16A34A"},
        }
        for row in coefs.itertuples()
    ]
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 210, "right": 28, "top": 18, "bottom": 42},
        "xAxis": {
            "type": "value",
            "name": "Standardized log-odds coef.",
            "nameLocation": "middle",
            "nameGap": 26,
        },
        "yAxis": {"type": "category", "data": coefs["feature_label"].tolist()},
        "series": [
            {
                "name": "Coefficient",
                "type": "bar",
                "barMaxWidth": 26,
                "data": data,
            }
        ],
    }


def backtest_comparison_option(bt_sum: pd.DataFrame) -> dict:
    """Grouped bar chart comparing March 2011 vs June 2011 cohort sizes and churn rates."""
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0},
        "grid": {"left": 60, "right": 56, "top": 38, "bottom": 34},
        "dataset": {
            "source": bt_sum[["Backtest", "Retained", "Churned", "Actual Churn Rate"]].assign(
                churn_pct=lambda d: (d["Actual Churn Rate"] * 100).round(2)
            )
        },
        "xAxis": {"type": "category"},
        "yAxis": [
            {"type": "value", "name": "Customers", "axisLabel": {"formatter": "compact"}},
            {"type": "value", "name": "Churn %", "min": 0, "max": 100},
        ],
        "series": [
            {"name": "Retained", "type": "bar", "stack": "total", "barMaxWidth": 48, "itemStyle": {"color": "#16A34A"}, "encode": {"x": "Backtest", "y": "Retained"}},
            {"name": "Churned", "type": "bar", "stack": "total", "barMaxWidth": 48, "itemStyle": {"color": "#DC2626"}, "encode": {"x": "Backtest", "y": "Churned"}},
            {"name": "Actual churn %", "type": "line", "yAxisIndex": 1, "symbolSize": 8, "encode": {"x": "Backtest", "y": "churn_pct"}},
        ],
    }


def risk_actual_churn_option(risk_summary: pd.DataFrame) -> dict:
    """Compare predicted average churn probability vs observed churn rate by risk tier."""
    df = risk_summary.copy()
    df["pred_pct"] = (df["avg_predicted_churn"] * 100).round(2)
    df["act_pct"] = (df["actual_churn_rate"] * 100).round(2)
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0},
        "grid": {"left": 50, "right": 20, "top": 38, "bottom": 34},
        "dataset": {"source": df[["risk_category", "pred_pct", "act_pct"]]},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "name": "Churn rate (%)", "min": 0, "max": 100},
        "series": [
            {"name": "Avg predicted churn %", "type": "bar", "barMaxWidth": 34, "encode": {"x": "risk_category", "y": "pred_pct"}},
            {"name": "Actual churn %", "type": "bar", "barMaxWidth": 34, "encode": {"x": "risk_category", "y": "act_pct"}},
        ],
    }


def data_quality_funnel_option(dq: pd.DataFrame) -> dict:
    """Horizontal bar chart of transaction cleaning row counts."""
    keep_metrics = [
        "Original rows",
        "After missing customer IDs",
        "After cancelled invoices",
        "After invalid quantity and price",
        "After missing invoice dates",
        "Final clean rows",
    ]
    sub = dq[dq["metric"].isin(keep_metrics)].copy()
    sub["metric"] = pd.Categorical(sub["metric"], categories=keep_metrics[::-1], ordered=True)
    sub = sub.sort_values("metric")
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%,d"},
        "grid": {"left": 215, "right": 32, "top": 18, "bottom": 34},
        "xAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
        "yAxis": {"type": "category", "data": sub["metric"].astype(str).tolist()},
        "series": [
            {
                "name": "Transaction rows",
                "type": "bar",
                "barMaxWidth": 26,
                "data": [int(v) for v in sub["value"]],
            }
        ],
    }
