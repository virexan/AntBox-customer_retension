"""AntBox Customer Retention Intelligence Dashboard (v2.0 — Deployment-ready).

Strictly scoped to the 4 navigation sections defined in the v2.0 PRD:
1. Executive Overview
2. Retention Policy Simulator
3. Customer Decision Explorer
4. Model Reliability & Explainability
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from analytics import (  # noqa: E402
    OUT_DIR,
    POLICY_LABELS,
    compute_bootstrap_ci,
    compute_breakeven_heatmap,
    evaluate_customer_decision,
    evaluate_policies,
    load_dashboard_bundle,
)
from charts import (  # noqa: E402
    breakeven_heatmap_option,
    build_shap_beeswarm_figure,
    calibration_30bin_option,
    customer_shap_waterfall_option,
    drift_distribution_option,
    global_shap_importance_option,
    policy_profit_option,
    policy_saves_option,
    policy_spend_vs_budget_option,
    spend_actual_vs_pred_option,
)

st.set_page_config(
    page_icon=":material/analytics:",
    layout="wide",
)


@st.cache_data(show_spinner="Loading precomputed retention outputs...")
def get_bundle() -> dict:
    return load_dashboard_bundle(OUT_DIR)


def _init_state(defaults: dict) -> None:
    st.session_state.setdefault("sim_budget_gbp", float(defaults["budget_gbp"]))
    st.session_state.setdefault("sim_offer_cost_gbp", float(defaults["offer_cost_gbp"]))
    st.session_state.setdefault("sim_margin_pct", float(defaults["margin"] * 100.0))
    st.session_state.setdefault("sim_save_rate_pct", float(defaults["save_rate"] * 100.0))
    st.session_state.setdefault("sim_value_basis", "Last 90d spend")


def _render_sidebar_assumptions(defaults: dict) -> None:
    with st.sidebar:
        st.markdown("### **AntBox Retention**")
        st.caption("Customer Churn & Policy Optimization")
        st.markdown("#### Campaign assumptions")
        st.number_input(
            "Campaign budget (£)",
            min_value=0.0,
            max_value=200000.0,
            step=250.0,
            key="sim_budget_gbp",
            help=(
                f"Default £{defaults['budget_gbp']:,.0f} = {defaults['budget_customers']} customers "
                f"(20% of June 2011 cohort) × £{defaults['offer_cost_gbp']:.0f} offer cost."
            ),
        )
        st.number_input(
            "Offer cost per customer (£)",
            min_value=0.0,
            max_value=500.0,
            step=1.0,
            key="sim_offer_cost_gbp",
        )
        st.slider(
            "Profit margin (%)",
            min_value=5.0,
            max_value=100.0,
            step=1.0,
            key="sim_margin_pct",
        )
        st.slider(
            "Retention save rate (%)",
            min_value=1.0,
            max_value=100.0,
            step=1.0,
            key="sim_save_rate_pct",
        )
        st.selectbox(
            "Customer value basis",
            options=["Last 90d spend", "Predicted next-90d spend"],
            key="sim_value_basis",
            help=(
                "Last 90d spend reproduces outputs/retention_results.csv exactly at defaults. "
                "Predicted next-90d spend uses the out-of-time Ridge spend model."
            ),
        )
        st.caption("Assumptions drive live calculations on Policy Simulator and Customer Explorer.")


def _current_assumptions() -> dict:
    return {
        "budget_gbp": float(st.session_state.sim_budget_gbp),
        "offer_cost_gbp": float(st.session_state.sim_offer_cost_gbp),
        "margin": float(st.session_state.sim_margin_pct) / 100.0,
        "save_rate": float(st.session_state.sim_save_rate_pct) / 100.0,
        "value_basis": str(st.session_state.sim_value_basis),
    }


# ---------------------------------------------------------------------------
# PAGE 1: Executive Overview
# ---------------------------------------------------------------------------


def page_executive_overview() -> None:
    bundle = get_bundle()
    s = bundle["summary"]
    ds = s["dataset"]
    win = s["windows"]
    saved_metrics = pd.DataFrame(s["model_metrics_saved"])

    st.title("Executive overview", anchor=False)
    st.caption("AntBox Customer Churn Prediction & Retention Optimization · Online Retail II")

    st.subheader("Dataset summary")
    st.table(
        {
            "Total cleaned transactions": f"{ds['clean_rows']:,}",
            "Unique customers": f"{ds['unique_customers']:,}",
            "Total revenue": f"£{ds['clean_revenue_gbp']:,.2f}",
            "Duplicate transactions removed": f"{ds['duplicates_removed']:,}",
            "Data coverage": f"{ds['date_min']} to {ds['date_max']} (Dec 2009 – Dec 2011)",
        },
        border="horizontal",
        width="content",
        alt="Cleaned Online Retail II dataset summary statistics.",
    )

    st.subheader("Verified model performance")
    st.caption(
        f"Evaluated out-of-time on the June 2011 cohort ({win['eval_customers']:,} customers, "
        f"{win['eval_churn_rate']:.2%} observed churn rate)."
    )
    st.dataframe(
        saved_metrics,
        hide_index=True,
        width="content",
        column_config={
            "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
            "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
            "Brier Score": st.column_config.NumberColumn(format="%.4f"),
        },
        alt="Saved Logistic Regression and Recency Baseline performance metrics on June 2011 cohort.",
    )

    c1, c2 = st.columns(2)
    with c1.card("Churn definition"):
        st.markdown(
            f"- **Historical observation window:** {win['lookback_days']} days prior to cutoff.\n"
            f"- **Prediction window:** {win['prediction_days']} days after cutoff.\n"
            "- **Churn label (`1`):** No qualifying uncancelled positive purchase during the 90-day prediction window.\n"
            f"- **Chronological split:** Train on `{win['train_cutoff']}` ({win['train_customers']:,} customers); "
            f"test on `{win['eval_cutoff']}` ({win['eval_customers']:,} customers)."
        )
    with c2.card("Business objective"):
        st.markdown(
            "Predict which active customers are likely to stop purchasing over the next 90 days, "
            "then combine calibrated churn probabilities with **customer value**, **profit margin**, "
            "**save rate**, and **offer cost** to target only economically viable customers inside a fixed budget."
        )


# ---------------------------------------------------------------------------
# PAGE 2: Retention Policy Simulator
# ---------------------------------------------------------------------------


def page_policy_simulator() -> None:
    bundle = get_bundle()
    eval_df = bundle["eval_customers"]
    assump = _current_assumptions()

    policy_df, selected = evaluate_policies(eval_df, **assump)

    st.title("Retention policy simulator", anchor=False)
    st.caption(
        f"Live simulation on {len(eval_df):,} June 2011 evaluation customers · "
        f"Budget £{assump['budget_gbp']:,.0f} · Offer £{assump['offer_cost_gbp']:,.2f} · "
        f"Margin {assump['margin']:.0%} · Save rate {assump['save_rate']:.0%} · "
        f"Value basis: {assump['value_basis']}"
    )

    if assump["value_basis"] == "Last 90d spend":
        st.caption(
            "Policy definitions preserved from `src/retention_strategy.py`: "
            "**Policy A** = Heuristic (`last90_spend`), **Policy B** = Churn Only (`ml_probability`), "
            "**Policy C** = Expected Value (`EV > 0`)."
        )

    st.subheader("Policy comparison")
    disp_cols = [
        "Policy",
        "Customers targeted",
        "Campaign spend (£)",
        "Expected saves",
        "Save rate",
        "Expected retained revenue (£)",
        "Expected net profit (£)",
        "ROI (%)",
        "Simulated net profit (£)",
    ]
    st.dataframe(
        policy_df[disp_cols],
        hide_index=True,
        column_config={
            "Customers targeted": st.column_config.NumberColumn(format="%d"),
            "Campaign spend (£)": st.column_config.NumberColumn(format="£%,.2f"),
            "Expected saves": st.column_config.NumberColumn(format="%.1f"),
            "Save rate": st.column_config.NumberColumn(format="percent"),
            "Expected retained revenue (£)": st.column_config.NumberColumn(format="£%,.2f"),
            "Expected net profit (£)": st.column_config.NumberColumn(format="£%,.2f"),
            "ROI (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "Simulated net profit (£)": st.column_config.NumberColumn(format="£%,.2f"),
        },
        alt="Comparison of Policy A, Policy B, and Policy C under current financial assumptions.",
    )
    st.caption(
        "**Expected net profit** uses predicted churn probabilities (decision-time estimate). "
        "**Simulated net profit** uses observed June–Aug 2011 churn labels strictly for retrospective evaluation."
    )

    c1, c2, c3 = st.columns(3)
    with c1.card("Expected vs simulated profit (£)"):
        st.echarts_chart(
            policy_profit_option(policy_df),
            height=265,
            alt="Grouped bar chart comparing expected and simulated net profit across Policies A, B, and C.",
        )
    with c2.card("Campaign spend vs budget (£)"):
        st.echarts_chart(
            policy_spend_vs_budget_option(policy_df, assump["budget_gbp"]),
            height=265,
            alt="Bar chart showing campaign spend per policy against the configured budget limit.",
        )
    with c3.card("Expected saves comparison"):
        st.echarts_chart(
            policy_saves_option(policy_df),
            height=265,
            alt="Grouped bar chart comparing expected and retrospective simulated customer saves across policies.",
        )

    # Individual Policy Analysis + Bootstrap 95% CI
    st.subheader("Individual policy analysis & bootstrap uncertainty")
    picked_code = st.segmented_control(
        "Select policy",
        options=["Policy A", "Policy B", "Policy C"],
        default="Policy C",
        required=True,
        key="sim_selected_policy",
    )
    prow = policy_df[policy_df["Policy Code"] == picked_code].iloc[0]
    p_grp = selected[picked_code]

    with st.grid(3, gap="small"):
        st.metric("Customers selected", f"{int(prow['Customers targeted']):,}", border=True, height="stretch")
        st.metric("Total spend", f"£{prow['Campaign spend (£)']:,.2f}", f"{prow['Budget utilization']:.1%} of budget", delta_color="off", border=True, height="stretch")
        st.metric("Expected saves", f"{prow['Expected saves']:,.1f}", f"{prow['Save rate']:.2%} save rate", delta_color="off", border=True, height="stretch")
        st.metric("Expected net profit", f"£{prow['Expected net profit (£)']:,.2f}", border=True, height="stretch")
        roi_txt = f"{prow['ROI (%)']:,.1f}%" if pd.notna(prow["ROI (%)"]) else "N/A"
        st.metric("Expected ROI", roi_txt, border=True, height="stretch")
        st.metric("Simulated profit (retro.)", f"£{prow['Simulated net profit (£)']:,.2f}", border=True, height="stretch")

    boot = compute_bootstrap_ci(
        p_grp,
        offer_cost_gbp=assump["offer_cost_gbp"],
        save_rate=assump["save_rate"],
        n_boot=1000,
        seed=42,
    )
    ci_df = pd.DataFrame(
        [
            ("Expected profit (£)", boot["expected_profit"]["lower"], boot["expected_profit"]["estimate"], boot["expected_profit"]["upper"]),
            ("Simulated realized profit (£)", boot["simulated_profit"]["lower"], boot["simulated_profit"]["estimate"], boot["simulated_profit"]["upper"]),
            ("Expected save rate", boot["expected_save_rate"]["lower"], boot["expected_save_rate"]["estimate"], boot["expected_save_rate"]["upper"]),
            ("Simulated save rate", boot["simulated_save_rate"]["lower"], boot["simulated_save_rate"]["estimate"], boot["simulated_save_rate"]["upper"]),
        ],
        columns=["Metric", "95% CI Lower", "Point Estimate", "95% CI Upper"],
    )
    st.caption(f"Reproducible bootstrap 95% confidence intervals for **{POLICY_LABELS[picked_code]}** (1,000 resamples, seed=42).")
    st.dataframe(
        ci_df,
        hide_index=True,
        width="content",
        column_config={
            "95% CI Lower": st.column_config.NumberColumn(format="%.4f"),
            "Point Estimate": st.column_config.NumberColumn(format="%.4f"),
            "95% CI Upper": st.column_config.NumberColumn(format="%.4f"),
        },
        alt=f"Bootstrap 95% confidence intervals for profit and save rate under {POLICY_LABELS[picked_code]}.",
    )

    # Save-rate × Margin Break-Even Heatmap
    st.subheader("Save-rate and margin break-even heatmap")
    srs, mgs, z_data = compute_breakeven_heatmap(
        eval_df,
        picked_code,
        budget_gbp=assump["budget_gbp"],
        offer_cost_gbp=assump["offer_cost_gbp"],
        value_basis=assump["value_basis"],
    )
    with st.card(
        f"Expected net profit (£) sensitivity — {POLICY_LABELS[picked_code]}",
        caption="Green = profitable (> £0) · White = break-even (~£0) · Red = unprofitable (< £0)",
    ):
        st.echarts_chart(
            breakeven_heatmap_option(srs, mgs, z_data),
            height=360,
            alt=f"Heatmap of expected net profit across save rate and profit margin combinations for {POLICY_LABELS[picked_code]}.",
        )


# ---------------------------------------------------------------------------
# PAGE 3: Customer Decision Explorer
# ---------------------------------------------------------------------------


def page_customer_explorer() -> None:
    bundle = get_bundle()
    eval_df = bundle["eval_customers"]
    assump = _current_assumptions()

    st.title("Customer decision explorer", anchor=False)
    st.caption(
        "Inspect an actual June 2011 evaluation customer, evaluate Target vs Skip economics "
        "under the current sidebar assumptions, and view exact LinearSHAP feature contributions."
    )

    all_ids = sorted(eval_df["customer_id"].astype(int).tolist())
    col_pick, col_search = st.columns([2, 1])
    search_txt = col_search.text_input("Filter customer ID", placeholder="e.g. 15749", key="cust_search_txt")
    filtered_ids = [cid for cid in all_ids if search_txt.strip() in str(cid)] if search_txt.strip() else all_ids
    if not filtered_ids:
        st.warning("No evaluation customer IDs match that search.")
        return

    default_idx = filtered_ids.index(15749) if 15749 in filtered_ids else 0
    selected_id = col_pick.selectbox(
        "Select evaluation customer",
        options=filtered_ids,
        index=default_idx,
        key="cust_selected_id",
    )

    res = evaluate_customer_decision(eval_df, int(selected_id), **assump)
    row = res["row"]

    # Recommendation Banner
    if res["decision"] == "TARGET":
        st.success(res["reason"], title="Recommendation: TARGET", icon=":material/check_circle:")
    else:
        st.warning(res["reason"], title="Recommendation: SKIP", icon=":material/cancel:")

    # Risk Profile + Financial Breakdown
    c1, c2 = st.columns(2)
    with c1.card("Customer risk profile"):
        m1, m2, m3 = st.columns(3)
        m1.metric("Churn probability", f"{row['ml_probability']:.1%}")
        m2.metric("Actual outcome (retro.)", "Churned" if int(row["churn"]) == 1 else "Retained")
        m3.metric("Segment", f"{row['segment_channel']} · {row['segment_repeat']}")
        st.table(
            {
                "Customer ID": str(int(row["customer_id"])),
                "Country": str(row["country"]),
                "Recency (days)": f"{int(row['recency'])}",
                "Frequency (365d orders)": f"{int(row['frequency'])}",
                "Total units (365d)": f"{int(row['total_qty']):,}",
                "Monetary value (365d)": f"£{row['monetary']:,.2f}",
                "Average order value": f"£{row['avg_order']:,.2f}",
                "Last 90d spend": f"£{row['last90_spend']:,.2f}",
            },
            border="horizontal",
            width="content",
            alt=f"Historical profile and predictive features for customer {int(row['customer_id'])}.",
        )

    with c2.card("Expected retention value"):
        st.table(
            {
                "Value basis used": res["value_basis"],
                "Customer value input": f"£{res['selected_value']:,.2f}",
                "Expected retained revenue": f"£{res['expected_retained_rev']:,.2f}",
                "Expected contribution (× margin)": f"£{res['expected_contribution']:,.2f}",
                "Offer cost": f"£{res['offer_cost_gbp']:,.2f}",
                "Expected net value": f"£{res['expected_net_value']:,.2f}",
                "Predicted next-90d spend (if retained)": (
                    f"£{res['estimated_value_if_retained']:,.2f} "
                    f"(90% PI: £{res['pi_low']:,.0f} – £{res['pi_high']:,.0f})"
                ),
            },
            border="horizontal",
            width="content",
            alt=f"Expected financial value breakdown for customer {int(row['customer_id'])}.",
        )
        st.caption(
            "Formula: `Expected Net Value = (Churn Prob × Save Rate × Customer Value × Margin) − Offer Cost`. "
            "Decision uses predicted probability only (never actual churn label)."
        )

    # Individual LinearSHAP Explanation
    shap_df = res["shap_df"]
    with st.card(
        "Customer-level SHAP explanation (exact LinearSHAP, log-odds)",
        caption=(
            f"Base value (train logit intercept): {res['shap_base_value']:.4f} · "
            f"Sum (base + SHAP): {res['shap_sum_logit']:.4f} · "
            f"Implied prob: {1.0 / (1.0 + np.exp(-res['shap_sum_logit'])):.2%}"
        ),
    ):
        s_left, s_right = st.columns([3, 2])
        with s_left:
            st.echarts_chart(
                customer_shap_waterfall_option(shap_df),
                height=265,
                alt=f"Individual LinearSHAP feature contributions to churn log-odds for customer {int(row['customer_id'])}.",
            )
        with s_right:
            st.dataframe(
                shap_df.sort_values("shap_value", key=np.abs, ascending=False)[
                    ["label", "value", "shap_value", "direction"]
                ],
                hide_index=True,
                column_config={
                    "label": "Feature",
                    "value": st.column_config.NumberColumn("Value", format="%,.2f"),
                    "shap_value": st.column_config.NumberColumn("SHAP (log-odds)", format="%+.4f"),
                    "direction": "Effect",
                },
                alt=f"Tabular SHAP contribution values for customer {int(row['customer_id'])}.",
            )


# ---------------------------------------------------------------------------
# PAGE 4: Model Reliability & Explainability
# ---------------------------------------------------------------------------


def page_model_reliability() -> None:
    bundle = get_bundle()
    s = bundle["summary"]
    eval_df = bundle["eval_customers"]
    cal_bins = bundle["calibration_bins"]
    drift_df = bundle["drift_report"]
    drift_dist = bundle["drift_distributions"]
    seg_audit = bundle["segment_audit"]

    st.title("Model reliability & explainability", anchor=False)
    st.caption(
        "Diagnostic audit of calibration, chronological validation, seasonal drift, "
        "segment performance, retained-customer spend forecasting, and global SHAP explanations."
    )

    # A. 30-Bin Probability Calibration
    st.subheader("A. 30-bin probability calibration")
    cal = s["calibration"]
    cal_tbl = pd.DataFrame(
        [
            {"Variant": "Raw Logistic Regression", "ECE (30-bin)": cal["raw"]["ece_30"], "Brier Score": cal["raw"]["brier"], "ROC-AUC": cal["raw"]["roc_auc"], "PR-AUC": cal["raw"]["pr_auc"]},
            {"Variant": "Platt Calibrated (fit on Train OOF)", "ECE (30-bin)": cal["platt"]["ece_30"], "Brier Score": cal["platt"]["brier"], "ROC-AUC": cal["platt"]["roc_auc"], "PR-AUC": cal["platt"]["pr_auc"]},
            {"Variant": "Isotonic Calibrated (fit on Train OOF)", "ECE (30-bin)": cal["isotonic"]["ece_30"], "Brier Score": cal["isotonic"]["brier"], "ROC-AUC": cal["isotonic"]["roc_auc"], "PR-AUC": cal["isotonic"]["pr_auc"]},
        ]
    )
    c1, c2 = st.columns([3, 2])
    with c1.card("30-bin reliability diagram"):
        st.echarts_chart(
            calibration_30bin_option(cal_bins),
            height=300,
            alt="30-bin reliability curve comparing Raw, Platt-calibrated, and Isotonic-calibrated churn probabilities against observed churn rates.",
        )
    with c2.card("Before vs after calibration"):
        st.dataframe(
            cal_tbl,
            hide_index=True,
            column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["ECE (30-bin)", "Brier Score", "ROC-AUC", "PR-AUC"]},
            alt="30-bin ECE, Brier Score, ROC-AUC, and PR-AUC before and after post-hoc calibration.",
        )
        st.caption(
            "Both Platt and Isotonic calibrators were fitted strictly on **March 2011 out-of-fold predictions** "
            "(never on June 2011 test labels). Logistic Regression is already well-calibrated (`ECE = 0.0315`); "
            "Platt leaves metrics essentially unchanged while Isotonic slightly reduces 30-bin ECE (`0.0290`) at a small Brier/PR-AUC trade-off."
        )

    # B. In-Time vs Out-of-Time Validation
    st.subheader("B. In-time vs out-of-time validation")
    val_it = s["validation"]["in_time_cv"]
    val_oot = s["validation"]["out_of_time"]
    val_base = s["validation"]["baseline_oot"]
    val_tbl = pd.DataFrame(
        [
            {"Evaluation": val_it["name"], "ROC-AUC": val_it["roc_auc"], "PR-AUC": val_it["pr_auc"], "Brier Score": val_it["brier"], "ECE (30-bin)": val_it["ece_30"]},
            {"Evaluation": val_oot["name"], "ROC-AUC": val_oot["roc_auc"], "PR-AUC": val_oot["pr_auc"], "Brier Score": val_oot["brier"], "ECE (30-bin)": val_oot["ece_30"]},
            {"Evaluation": "Delta (OOT − In-time)", "ROC-AUC": val_oot["roc_auc"] - val_it["roc_auc"], "PR-AUC": val_oot["pr_auc"] - val_it["pr_auc"], "Brier Score": val_oot["brier"] - val_it["brier"], "ECE (30-bin)": val_oot["ece_30"] - val_it["ece_30"]},
            {"Evaluation": val_base["name"], "ROC-AUC": val_base["roc_auc"], "PR-AUC": val_base["pr_auc"], "Brier Score": val_base["brier"], "ECE (30-bin)": val_base["ece_30"]},
        ]
    )
    st.dataframe(
        val_tbl,
        hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["ROC-AUC", "PR-AUC", "Brier Score", "ECE (30-bin)"]},
        alt="In-time 5-fold CV versus out-of-time June 2011 test validation metrics and deltas.",
    )

    # C. Temporal Drift Analysis (PSI & KS)
    st.subheader("C. Temporal drift analysis (PSI & KS)")
    d_comp = st.segmented_control(
        "Comparison window",
        options=["Q4 2010 vs Q1–Q3 2010", "June 2011 vs March 2011"],
        default="Q4 2010 vs Q1–Q3 2010",
        required=True,
        key="drift_comp",
    )
    d_sub = drift_df[drift_df["comparison"] == d_comp].sort_values("psi", ascending=False)
    dc1, dc2 = st.columns([3, 2])
    with dc1:
        st.dataframe(
            d_sub[["feature", "baseline_median", "current_median", "psi", "ks_stat", "ks_pvalue", "psi_flag"]],
            hide_index=True,
            column_config={
                "feature": "Feature",
                "baseline_median": st.column_config.NumberColumn("Base median", format="%,.2f"),
                "current_median": st.column_config.NumberColumn("Comp median", format="%,.2f"),
                "psi": st.column_config.NumberColumn("PSI", format="%.4f"),
                "ks_stat": st.column_config.NumberColumn("KS stat", format="%.4f"),
                "ks_pvalue": st.column_config.NumberColumn("KS p-value", format="%.2e"),
                "psi_flag": "PSI band",
            },
            alt=f"PSI and Kolmogorov-Smirnov drift statistics for {d_comp}.",
        )
    with dc2:
        feat_opts = d_sub["feature"].tolist()
        pick_feat = st.selectbox("Inspect feature distribution", options=feat_opts, key="drift_feat")
        dist_sub = drift_dist[(drift_dist["comparison"] == d_comp) & (drift_dist["feature"] == pick_feat)]
        st.echarts_chart(
            drift_distribution_option(
                dist_sub,
                str(dist_sub["base_label"].iloc[0]),
                str(dist_sub["comp_label"].iloc[0]),
            ),
            height=250,
            alt=f"Empirical distribution comparison for {pick_feat} across {d_comp}.",
        )
    st.caption(
        "Statistical drift (PSI/KS) highlights distribution shifts such as holiday buying in Q4 2010 "
        "or seasonal recency timing; it does **not** by itself prove model failure (OOT ROC-AUC remained strong at `0.7945`)."
    )

    # D. Segment-level Audit
    st.subheader("D. Segment-level audit")
    st.dataframe(
        seg_audit[
            [
                "audit_dimension",
                "segment",
                "customers",
                "churn_rate",
                "roc_auc",
                "pr_auc",
                "brier_score",
                "ev_targeted",
                "ev_expected_save_rate",
                "ev_simulated_save_rate",
                "notes",
            ]
        ],
        hide_index=True,
        column_config={
            "audit_dimension": "Audit pair",
            "segment": "Segment",
            "customers": st.column_config.NumberColumn("Customers", format="%d"),
            "churn_rate": st.column_config.NumberColumn("Churn rate", format="percent"),
            "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
            "brier_score": st.column_config.NumberColumn("Brier", format="%.4f"),
            "ev_targeted": st.column_config.NumberColumn("EV targeted", format="%d"),
            "ev_expected_save_rate": st.column_config.NumberColumn("Exp. save rate", format="percent"),
            "ev_simulated_save_rate": st.column_config.NumberColumn("Sim. save rate", format="percent"),
            "notes": "Notes",
        },
        alt="Model and Expected Value policy audit across Wholesale/Retail, Single/Repeat, and UK/International segments.",
    )
    st.caption("Each audit pair sums strictly to **4,338** evaluation customers. Wholesale has `n = 44` (9 churned) — interpret cautiously.")

    # E. Retained Customer Next-Quarter Spend Model
    st.subheader("E. Retained-customer spend model & wholesale Q1 intervals")
    sp = s["spend_model"]
    ws = sp["wholesale"]
    sm1, sm2, sm3, sm4 = st.columns(4)
    sm1.metric("Out-of-time Log-R²", f"{sp['log_r2']:.4f}", f"Train {sp['train_n']:,} / Test {sp['test_n']:,}", delta_color="off", border=True)
    sm2.metric("Out-of-time MAE", f"£{sp['mae_gbp']:,.2f}", f"RMSE £{sp['rmse_gbp']:,.2f}", delta_color="off", border=True)
    sm3.metric("Overall 90% PI coverage", f"{sp['overall_pi90_coverage']:.1%}", f"Retail {sp['retail_pi90_coverage']:.1%}", delta_color="off", border=True)
    sm4.metric("Wholesale 90% PI coverage", f"{ws['wholesale_pi90_coverage_oot']:.1%}", f"n={ws['n_wholesale_retained_eval']} retained eval", delta_color="off", border=True)

    sc1, sc2 = st.columns([3, 2])
    with sc1.card("Actual vs predicted next-90d spend (retained June 2011)"):
        st.echarts_chart(
            spend_actual_vs_pred_option(eval_df),
            height=275,
            alt="Log-scale scatter plot of actual versus predicted next-90-day spend for retained Retail and Wholesale customers.",
        )
    with sc2.card("Wholesale Q1 / next-quarter interval summary"):
        st.table(
            {
                "Model": "Ridge (alpha=5.0), log1p target",
                "Target horizon": "Next 90 days (£, churn == 0)",
                "Interval method": "Segment-specific 5th–95th pct OOF residuals",
                "Wholesale Q1 2011 total rev.": f"£{ws['wholesale_q1_2011_total_rev']:,.2f}",
                "Wholesale Q1 2011 median rev.": f"£{ws['wholesale_q1_2011_median_rev']:,.2f}",
                "Wholesale Q1 OOF PI90 cov.": f"{ws['wholesale_q1_oof_coverage']:.1%}",
                "Wholesale OOT actual mean": f"£{ws['wholesale_actual_mean_next90']:,.2f}",
                "Wholesale OOT pred. mean": f"£{ws['wholesale_pred_mean_next90']:,.2f}",
            },
            border="horizontal",
            width="content",
            alt="Wholesale Q1 and next-quarter spend prediction interval summary.",
        )

    # F. Global SHAP Explanation
    st.subheader("F. Global SHAP explanation (exact LinearSHAP)")
    sh1, sh2 = st.columns([3, 2])
    with sh1.card("SHAP summary / beeswarm plot", caption="Sample of 1,200 June 2011 customers (seed=42)"):
        fig = build_shap_beeswarm_figure(eval_df, sample_size=1200)
        st.pyplot(fig, alt="SHAP beeswarm plot showing log-odds impact and feature-value direction across the evaluation population.")
        plt.close(fig)
    with sh2.card("Global feature importance (mean |SHAP|)"):
        st.echarts_chart(
            global_shap_importance_option(eval_df),
            height=280,
            alt="Horizontal bar chart of mean absolute SHAP values ranking feature importance.",
        )
        st.caption(
            f"Exact additivity verified vs. saved `predictions.csv`: "
            f"`max error = {s['validation']['shap_additivity_max_error']:.2e}`. "
            "SHAP shows model attribution, not causation."
        )


# ---------------------------------------------------------------------------
# Entrypoint — exactly 4 primary navigation sections
# ---------------------------------------------------------------------------

try:
    bundle = get_bundle()
except FileNotFoundError as exc:
    st.error(str(exc), title="Missing precomputed outputs", icon=":material/error:")
    st.stop()

_init_state(bundle["summary"]["defaults"])

pages = [
    st.Page(page_executive_overview, title="Executive Overview", url_path="overview", default=True),
    st.Page(page_policy_simulator, title="Retention Policy Simulator", url_path="simulator"),
    st.Page(page_customer_explorer, title="Customer Decision Explorer", url_path="explorer"),
    st.Page(page_model_reliability, title="Model Reliability & Explainability", url_path="reliability"),
]

current_page = st.navigation(pages)
_render_sidebar_assumptions(bundle["summary"]["defaults"])
current_page.run()
