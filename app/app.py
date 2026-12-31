"""RETENSA — Customer Retention Intelligence & Revenue Recovery Platform."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from analytics import (  # noqa: E402
    DEFAULT_ACTION_MAP,
    DEFAULT_BUDGET_PCT,
    DEFAULT_COST,
    DEFAULT_COST_MAP,
    DEFAULT_HIGH_RISK_THRESHOLD,
    DEFAULT_HIGH_VALUE_QUANTILE,
    DEFAULT_MARGIN,
    DEFAULT_MEDIUM_RISK_THRESHOLD,
    DEFAULT_SAVE_RATE,
    EVAL_CUTOFF,
    OUTPUT_DIR,
    RISK_ORDER,
    build_customer_frame,
    build_excel_workbook,
    build_reports,
    compute_backtest_summary,
    compute_model_diagnostics,
    compute_monthly_activity,
    compute_policy_comparison,
    compute_revenue_metrics,
    compute_risk_summary,
    compute_scenario_roi,
    dataframe_to_csv_bytes,
    enrich_customers,
    explain_customer_risk,
    generate_executive_insights,
    load_raw_outputs,
)
from charts import (  # noqa: E402
    backtest_comparison_option,
    confusion_matrix_option,
    curve_comparison_option,
    data_quality_funnel_option,
    feature_coefficients_option,
    model_metrics_grouped_option,
    monthly_activity_option,
    policy_comparison_option,
    retention_vs_churn_donut,
    revenue_exposure_bar_option,
    risk_actual_churn_option,
    risk_donut_option,
    scenario_breakdown_option,
    segment_bubble_option,
    value_vs_churn_scatter_option,
)

st.set_page_config(
    page_icon=":material/monitoring:",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Cached loaders (no retraining on normal UI interactions)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Loading retention pipeline outputs...")
def get_raw_data() -> dict[str, pd.DataFrame]:
    return load_raw_outputs(OUTPUT_DIR)


@st.cache_data(show_spinner=False)
def get_base_customers() -> pd.DataFrame:
    return build_customer_frame(get_raw_data())


@st.cache_data(show_spinner=False)
def get_monthly_activity() -> pd.DataFrame:
    return compute_monthly_activity(get_raw_data()["transactions"])


@st.cache_data(show_spinner=False)
def get_diagnostics(cls_threshold: float) -> dict:
    return compute_model_diagnostics(get_raw_data(), cls_threshold=cls_threshold)


@st.cache_data(show_spinner=False)
def get_backtest_summary() -> pd.DataFrame:
    return compute_backtest_summary(get_raw_data())


def _risk_badge(category: str) -> str:
    if category == "High Risk":
        return ":red-badge[High Risk]"
    if category == "Medium Risk":
        return ":orange-badge[Medium Risk]"
    return ":green-badge[Low Risk]"


def _get_enriched() -> pd.DataFrame:
    action_map = st.session_state.get("strategy_action_map", DEFAULT_ACTION_MAP)
    cost_map = st.session_state.get("strategy_cost_map", DEFAULT_COST_MAP)
    weights = (
        float(st.session_state.get("w_prob", 45)),
        float(st.session_state.get("w_val", 40)),
        float(st.session_state.get("w_freq", 15)),
    )
    return enrich_customers(
        get_base_customers(),
        high_threshold=st.session_state.high_risk_threshold,
        medium_threshold=st.session_state.medium_risk_threshold,
        value_quantile=st.session_state.value_quantile,
        action_map=action_map,
        cost_map=cost_map,
        weights=weights,
    )


def _init_defaults() -> None:
    st.session_state.setdefault("high_risk_threshold", DEFAULT_HIGH_RISK_THRESHOLD)
    st.session_state.setdefault("medium_risk_threshold", DEFAULT_MEDIUM_RISK_THRESHOLD)
    st.session_state.setdefault("value_quantile", DEFAULT_HIGH_VALUE_QUANTILE)
    st.session_state.setdefault("scenario_response_rate", 0.35)
    st.session_state.setdefault("scenario_success_rate", DEFAULT_SAVE_RATE)
    st.session_state.setdefault("scenario_cost_per_customer", DEFAULT_COST)
    st.session_state.setdefault("scenario_gross_margin", DEFAULT_MARGIN)
    st.session_state.setdefault("w_prob", 45)
    st.session_state.setdefault("w_val", 40)
    st.session_state.setdefault("w_freq", 15)
    st.session_state.setdefault("cls_threshold", 0.50)


def _render_sidebar_controls() -> None:
    with st.sidebar:
        st.markdown("### :material/monitoring: **RETENSA**")
        st.caption("Customer Retention Intelligence")
        st.badge("Historical snapshot · 2011-06-01", icon=":material/history:", color="blue")

        st.markdown("#### Segmentation thresholds")
        high_t = st.slider(
            "High risk threshold",
            min_value=0.50,
            max_value=0.95,
            step=0.05,
            key="high_risk_threshold",
            help="Configurable operational cutoff for High Risk classification (not statistically validated).",
        )
        med_max = max(0.10, round(high_t - 0.05, 2))
        if st.session_state.medium_risk_threshold > med_max:
            st.session_state.medium_risk_threshold = med_max
        st.slider(
            "Medium risk threshold",
            min_value=0.10,
            max_value=med_max,
            step=0.05,
            key="medium_risk_threshold",
            help="Customers between this value and the High Risk cutoff are labeled Medium Risk.",
        )
        st.slider(
            "High-value quantile",
            min_value=0.50,
            max_value=0.95,
            step=0.05,
            key="value_quantile",
            help="Customers at or above this percentile of 365-day monetary value are flagged High Value.",
        )
        st.caption(
            "Thresholds are configurable business rules, not statistically optimal cutoffs. "
            "Currency retains `$` formatting from the existing pipeline."
        )


def _customer_column_config() -> dict:
    return {
        "customer_id": st.column_config.NumberColumn("Customer ID", format="%d", pinned=True),
        "ml_probability": st.column_config.ProgressColumn(
            "Churn prob.",
            min_value=0.0,
            max_value=1.0,
            format="%.1f%%",
            help="Predicted 90-day churn probability (Logistic Regression).",
        ),
        "risk_category": st.column_config.TextColumn("Risk category"),
        "recency": st.column_config.NumberColumn("Recency (d)", format="%d"),
        "frequency": st.column_config.NumberColumn("Orders (365d)", format="%d"),
        "monetary": st.column_config.NumberColumn("Monetary (365d)", format="$%,.2f"),
        "avg_order": st.column_config.NumberColumn("Avg order", format="$%,.2f"),
        "last90_spend": st.column_config.NumberColumn("Last 90d spend", format="$%,.2f"),
        "historical_revenue": st.column_config.NumberColumn("Pre-cutoff rev.", format="$%,.2f"),
        "customer_segment": st.column_config.TextColumn("Segment"),
        "recommended_action": st.column_config.TextColumn("Recommended action"),
        "priority_score": st.column_config.NumberColumn("Priority (0–100)", format="%.1f"),
        "expected_value": st.column_config.NumberColumn("Baseline EV", format="$%,.2f"),
    }


def _display_prob_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Scale ml_probability is kept 0-1; ProgressColumn expects 0-1 with format='%.2f' or percent."""
    out = df.copy()
    out["ml_probability"] = out["ml_probability"] * 100.0
    return out


# ---------------------------------------------------------------------------
# Phase 1 Core Pages
# ---------------------------------------------------------------------------


def page_executive_overview() -> None:
    df = _get_enriched()
    rev = compute_revenue_metrics(df)
    risk_sum = compute_risk_summary(df)
    insights = generate_executive_insights(df, rev)
    monthly = get_monthly_activity()
    metrics = get_raw_data()["metrics"]

    st.title("Understand churn. Protect revenue. Retain customers.", anchor=False)
    st.caption(
        f"Online Retail II historical evaluation · Cutoff {EVAL_CUTOFF.date()} · "
        f"90-day churn window · Model ROC-AUC {metrics['ROC-AUC'].max():.4f} · "
        f"PR-AUC {metrics['PR-AUC'].max():.4f}"
    )

    # Six PRD KPI cards in a balanced 3x2 grid
    with st.grid(3, gap="medium"):
        st.metric(
            "Total customers",
            f"{rev['total_customers']:,}",
            border=True,
            height="stretch",
            help="Unique customers active in the 365 days prior to 2011-06-01.",
        )
        st.metric(
            "High-risk customers",
            f"{rev['high_risk_customers']:,}",
            f"{rev['high_risk_customers'] / rev['total_customers']:.1%} of base" if rev["total_customers"] else "0%",
            delta_color="off",
            border=True,
            height="stretch",
            help=f"Customers with predicted churn probability ≥ {st.session_state.high_risk_threshold:.0%}.",
        )
        st.metric(
            "Medium-risk customers",
            f"{rev['medium_risk_customers']:,}",
            f"{rev['medium_risk_customers'] / rev['total_customers']:.1%} of base" if rev["total_customers"] else "0%",
            delta_color="off",
            border=True,
            height="stretch",
            help=(
                f"Customers with predicted churn probability between "
                f"{st.session_state.medium_risk_threshold:.0%} and {st.session_state.high_risk_threshold:.0%}."
            ),
        )
        st.metric(
            "Revenue at risk (365d hist.)",
            f"${rev['revenue_at_risk_365d']:,.0f}",
            f"{rev['revenue_at_risk_share']:.1%} of cohort spend",
            delta_color="off",
            border=True,
            height="stretch",
            help=(
                "Historical 365-day spend of High- and Medium-risk customers. "
                "Measures exposure, not guaranteed lost future revenue."
            ),
        )
        st.metric(
            "Predicted churn rate",
            f"{rev['predicted_churn_rate']:.1%}",
            f"Actual: {rev['actual_churn_rate']:.1%}",
            delta_color="off",
            border=True,
            height="stretch",
            help="Mean predicted 90-day churn probability compared with observed June–Aug 2011 churn.",
        )
        st.metric(
            "Retention opportunities",
            f"{rev['positive_ev_opportunities']:,}",
            f"{rev['high_value_at_risk_customers']:,} high-value at risk",
            delta_color="off",
            border=True,
            height="stretch",
            help="Customers with positive baseline expected value (25% save rate, 30% margin, $15 cost).",
        )

    st.space("small")

    # Charts Row 1: Risk distribution + Revenue exposure
    c1, c2 = st.columns(2)
    with c1.card(
        "Customer risk distribution",
        icon=":material/donut_large:",
        caption="Share of evaluated customers by risk tier",
    ):
        st.echarts_chart(
            risk_donut_option(risk_sum),
            height=300,
            alt=(
                f"Customer risk distribution: {rev['high_risk_customers']} High Risk, "
                f"{rev['medium_risk_customers']} Medium Risk, {rev['low_risk_customers']} Low Risk."
            ),
        )

    with c2.card(
        "Historical revenue exposure by risk",
        icon=":material/bar_chart:",
        caption="365-day historical spend (not guaranteed lost revenue)",
    ):
        st.echarts_chart(
            revenue_exposure_bar_option(risk_sum),
            height=300,
            alt=(
                f"Historical 365-day spend by risk tier, with High Risk at "
                f"${rev['high_risk_monetary']:,.0f} and Medium Risk at ${rev['medium_risk_monetary']:,.0f}."
            ),
        )

    # Charts Row 2: Retention vs churn + Monthly activity trend
    c3, c4 = st.columns([1, 2])
    retained_n = int((df["churn"] == 0).sum())
    churned_n = int((df["churn"] == 1).sum())
    with c3.card(
        "Observed retention vs churn",
        icon=":material/pie_chart:",
        caption="June 2011 90-day forward window",
    ):
        st.echarts_chart(
            retention_vs_churn_donut(retained_n, churned_n),
            height=300,
            alt=f"Observed 90-day outcome: {churned_n} churned and {retained_n} retained customers.",
        )

    with c4.card(
        "Customer activity trend over time",
        icon=":material/show_chart:",
        caption="Clean transactions across 2009-12 to 2011-12 (dashed line marks evaluation cutoff)",
    ):
        st.echarts_chart(
            monthly_activity_option(monthly),
            height=300,
            alt="Monthly clean revenue and active customer count from December 2009 to December 2011.",
        )

    # High-value customers at risk + Automated Executive Insights
    c5, c6 = st.columns([3, 2])
    hv_risk = (
        df[df["risk_category"].isin(["High Risk", "Medium Risk"]) & (df["value_tier"] == "High Value")]
        .sort_values("monetary", ascending=False)
        .head(15)
    )
    with c5.card(
        "High-value customers at risk",
        icon=":material/priority_high:",
        caption="Top 15 by 365-day historical spend",
    ):
        if hv_risk.empty:
            st.info("No high-value customers fall into the current risk thresholds.")
        else:
            disp = _display_prob_frame(
                hv_risk[
                    [
                        "customer_id",
                        "risk_category",
                        "ml_probability",
                        "monetary",
                        "recency",
                        "frequency",
                        "recommended_action",
                    ]
                ]
            )
            cfg = _customer_column_config()
            cfg["ml_probability"] = st.column_config.ProgressColumn(
                "Churn prob.", min_value=0.0, max_value=100.0, format="%.1f%%"
            )
            st.dataframe(
                disp,
                column_config=cfg,
                hide_index=True,
                height=340,
                alt="Top 15 high-value customers currently classified as High or Medium Risk.",
            )

    with c6.card(
        "Automated executive insights",
        icon=":material/lightbulb:",
        caption="Generated dynamically from actual cohort calculations",
    ):
        for item in insights:
            if item["tone"] == "warning":
                st.warning(item["detail"], title=item["title"], icon=":material/warning:")
            elif item["tone"] == "success":
                st.success(item["detail"], title=item["title"], icon=":material/check_circle:")
            else:
                st.info(item["detail"], title=item["title"], icon=":material/info:")

    with st.expander("How to read this dashboard (guide & formulas)", icon=":material/help:"):
        st.markdown(
            "- **Churn:** A customer active in the prior 365 days is labeled churned if they place no valid, positive, uncancelled order in the following 90 days.\n"
            "- **Churn probability:** The model's estimated likelihood (0%–100%) that a customer will churn during the 90-day window. High probability does *not* prove they will leave.\n"
            f"- **Risk tiers (configurable in the sidebar):** High Risk (≥ `{st.session_state.high_risk_threshold:.0%}`), "
            f"Medium Risk (`{st.session_state.medium_risk_threshold:.0%}`–`{st.session_state.high_risk_threshold:.0%}`), "
            f"Low Risk (< `{st.session_state.medium_risk_threshold:.0%}`). These are operational business rules, not statistically validated optima.\n"
            "- **Revenue at Risk formula:** `Revenue at Risk = Historical 365-day Monetary Value of High- + Medium-Risk Customers`. "
            "It measures historical spend exposure, not guaranteed lost future revenue.\n"
            "- **Dataset scope:** Historical Online Retail II transactions (Dec 2009 – Dec 2011), evaluated at the `2011-06-01` cutoff. Not a live production system."
        )

    st.caption(
        "Transparency note: This dashboard analyzes historical Online Retail II transactions (2009–2011) "
        "evaluated at the 2011-06-01 cutoff. High churn probability does not prove a customer will leave, "
        "and historical spend does not guarantee equivalent future loss."
    )


def page_customer_intelligence() -> None:
    df = _get_enriched()
    tx = get_raw_data()["transactions"]

    st.title("Customer intelligence", icon=":material/group:", anchor=False)
    st.caption(
        "Search, filter, and inspect individual customers strictly using pre-cutoff historical behavior "
        f"(< {EVAL_CUTOFF.date()}) and model predictions."
    )

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([2, 2, 2, 2])
        search_id = f1.text_input(
            "Search customer ID",
            placeholder="e.g. 12347",
            key="ci_search_id",
        )
        risk_sel = f2.pills(
            "Risk category",
            RISK_ORDER,
            default=RISK_ORDER,
            selection_mode="multi",
            key="ci_risk",
        )
        prob_range = f3.slider(
            "Churn probability range",
            min_value=0.0,
            max_value=1.0,
            value=(0.0, 1.0),
            step=0.05,
            key="ci_prob_range",
        )
        seg_options = sorted(df["customer_segment"].unique().tolist())
        seg_sel = f4.multiselect(
            "Customer segment",
            options=seg_options,
            default=[],
            placeholder="All segments",
            key="ci_segments",
        )

        g1, g2, g3 = st.columns(3)
        max_mon = float(df["monetary"].max()) if len(df) else 1000.0
        min_val = g1.number_input(
            "Minimum 365-day monetary value ($)",
            min_value=0.0,
            max_value=max_mon,
            value=0.0,
            step=100.0,
            key="ci_min_monetary",
        )
        max_freq = int(df["frequency"].max()) if len(df) else 1
        freq_range = g2.slider(
            "Purchase frequency (365d orders)",
            min_value=1,
            max_value=max(max_freq, 2),
            value=(1, max(max_freq, 2)),
            key="ci_freq_range",
        )
        max_rec = int(df["recency"].max()) if len(df) else 365
        rec_range = g3.slider(
            "Recency (days since last order)",
            min_value=0,
            max_value=max(max_rec, 1),
            value=(0, max(max_rec, 1)),
            key="ci_rec_range",
        )

    # Apply filters safely
    filt = df.copy()
    if risk_sel:
        filt = filt[filt["risk_category"].isin(risk_sel)]
    filt = filt[
        (filt["ml_probability"] >= prob_range[0])
        & (filt["ml_probability"] <= prob_range[1])
        & (filt["monetary"] >= min_val)
        & (filt["frequency"] >= freq_range[0])
        & (filt["frequency"] <= freq_range[1])
        & (filt["recency"] >= rec_range[0])
        & (filt["recency"] <= rec_range[1])
    ]
    if seg_sel:
        filt = filt[filt["customer_segment"].isin(seg_sel)]
    if search_id.strip():
        filt = filt[filt["customer_id"].astype(str).str.contains(search_id.strip(), na=False)]

    # Summary bar + export
    s1, s2, s3, s4 = st.columns([1, 1, 1, 1], vertical_alignment="bottom")
    s1.metric("Matching customers", f"{len(filt):,}", border=True)
    s2.metric(
        "Avg predicted churn",
        f"{filt['ml_probability'].mean():.1%}" if len(filt) else "—",
        border=True,
    )
    s3.metric(
        "Total 365d spend",
        f"${filt['monetary'].sum():,.0f}" if len(filt) else "$0",
        border=True,
    )
    export_cols = [
        "customer_id",
        "ml_probability",
        "risk_category",
        "recency",
        "frequency",
        "monetary",
        "avg_order",
        "last90_spend",
        "historical_revenue",
        "customer_segment",
        "recommended_action",
        "priority_score",
    ]
    s4.download_button(
        "Export filtered CSV",
        data=dataframe_to_csv_bytes(filt[export_cols].sort_values("ml_probability", ascending=False)),
        file_name=f"retensa_filtered_customers_{date.today().isoformat()}.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
        disabled=filt.empty,
    )

    if filt.empty:
        st.info("No customers match the selected filters. Adjust one or more filter ranges to continue.")
        return

    # Interactive scatter: Value vs Churn
    with st.card(
        "Customer value vs churn probability",
        icon=":material/scatter_plot:",
        caption="Top-right customers combine high churn risk with high historical spend",
    ) as scatter_card:
        log_toggle = scatter_card.header_extras.toggle("Log value axis", value=True, key="ci_log_axis")
        st.echarts_chart(
            value_vs_churn_scatter_option(filt, use_log_value=log_toggle),
            height=330,
            alt="Scatter plot of 365-day customer monetary value against predicted churn probability by risk category.",
        )

    # Filterable table with row selection
    table_cols = [
        "customer_id",
        "ml_probability",
        "risk_category",
        "recency",
        "frequency",
        "monetary",
        "avg_order",
        "historical_revenue",
        "customer_segment",
        "recommended_action",
    ]
    table_df = filt[table_cols].sort_values("ml_probability", ascending=False).reset_index(drop=True)
    display_df = _display_prob_frame(table_df)
    cfg = _customer_column_config()
    cfg["ml_probability"] = st.column_config.ProgressColumn(
        "Churn prob.", min_value=0.0, max_value=100.0, format="%.1f%%"
    )

    st.subheader("Customer directory", icon=":material/table_chart:")
    st.caption("Select a row to open the customer intelligence profile below.")
    event = st.dataframe(
        display_df,
        column_config=cfg,
        hide_index=True,
        height=380,
        on_select="rerun",
        selection_mode="single-row",
        key="ci_table",
        alt="Filtered customer directory with churn probability, risk tier, RFM metrics, and suggested actions.",
    )

    # Customer Intelligence Detail Panel
    selected_rows = event.selection.rows if event and event.selection else []
    default_cid = int(table_df.iloc[selected_rows[0]]["customer_id"]) if selected_rows else int(table_df.iloc[0]["customer_id"])
    cid_list = table_df["customer_id"].astype(int).tolist()
    chosen_cid = st.selectbox(
        "Inspect customer profile",
        options=cid_list,
        index=cid_list.index(default_cid) if default_cid in cid_list else 0,
        key="ci_profile_select",
        help="Pick any customer from the filtered table (or click a table row above).",
    )
    cust_row = df[df["customer_id"] == chosen_cid].iloc[0]

    with st.card(
        f"Customer {int(chosen_cid)} intelligence profile",
        icon=":material/person_search:",
        caption=f"{cust_row['country']} · First order {pd.Timestamp(cust_row['first_order']).date()} · Tenure {int(cust_row['tenure_days'])} days",
    ):
        st.markdown(
            f"**Classification:** {_risk_badge(cust_row['risk_category'])} · "
            f"**Value tier:** `{cust_row['value_tier']}` · "
            f"**Priority score:** `{cust_row['priority_score']:.1f} / 100`"
        )
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Churn probability", f"{cust_row['ml_probability']:.1%}")
        m2.metric("Recency", f"{int(cust_row['recency'])} days")
        m3.metric("365d orders", f"{int(cust_row['frequency']):,}")
        m4.metric("365d monetary", f"${cust_row['monetary']:,.2f}")
        m5.metric("Avg order value", f"${cust_row['avg_order']:,.2f}")

        st.info(
            f"Suggested action: **{cust_row['recommended_action']}** "
            f"(estimated unit cost: ${cust_row['est_campaign_cost']:,.2f}; "
            f"last 90d spend: ${cust_row['last90_spend']:,.2f}; "
            f"baseline EV: ${cust_row['expected_value']:,.2f}).",
            icon=":material/campaign:",
        )
        st.caption(explain_customer_risk(cust_row, df))

        # Predictive features summary
        feat_df = pd.DataFrame(
            [
                ("Recency (days since last order)", f"{int(cust_row['recency'])} days"),
                ("Order frequency (365-day)", f"{int(cust_row['frequency'])}"),
                ("Monetary value (365-day)", f"${cust_row['monetary']:,.2f}"),
                ("Total units ordered (365-day)", f"{int(cust_row['total_qty']):,}"),
                ("Average order value (365-day)", f"${cust_row['avg_order']:,.2f}"),
                ("Recency baseline probability", f"{cust_row['baseline_probability']:.1%}"),
                ("Observed 90d outcome (June–Aug 2011)", "Churned" if int(cust_row["churn"]) == 1 else "Retained"),
            ],
            columns=["Feature / Signal", "Value"],
        )
        p_col, t_col = st.columns([2, 3])
        with p_col:
            st.caption("Model inputs & evaluation record")
            st.dataframe(feat_df, hide_index=True, alt="Predictive feature values and observed outcome for selected customer.")
        with t_col:
            st.caption("Recent pre-cutoff transactions (< 2011-06-01, latest 25 lines)")
            cust_tx = (
                tx[(tx["customer_id"] == int(chosen_cid)) & (tx["invoicedate"] < EVAL_CUTOFF)]
                .sort_values("invoicedate", ascending=False)
                .head(25)[["invoicedate", "invoice", "description", "quantity", "price", "revenue"]]
            )
            if cust_tx.empty:
                st.caption("No cleaned pre-cutoff transaction lines found for this customer.")
            else:
                st.dataframe(
                    cust_tx,
                    hide_index=True,
                    height=260,
                    column_config={
                        "invoicedate": st.column_config.DatetimeColumn("Date", format="YYYY-MM-DD"),
                        "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                        "revenue": st.column_config.NumberColumn("Revenue", format="$%,.2f"),
                    },
                    alt=f"Recent pre-cutoff transaction lines for customer {int(chosen_cid)}.",
                )


def page_revenue_intelligence() -> None:
    df = _get_enriched()
    rev = compute_revenue_metrics(df)
    risk_sum = compute_risk_summary(df)

    st.title("Revenue at risk & business impact", icon=":material/paid:", anchor=False)
    st.caption(
        "Historical monetary exposure strictly within the 365-day observation window "
        "(2010-06-01 to 2011-06-01). Historical spend is NOT guaranteed lost future revenue."
    )

    with st.grid(4, gap="medium"):
        st.metric(
            "Total 365d monetary",
            f"${rev['total_monetary_365d']:,.0f}",
            border=True,
            height="stretch",
            help="Sum of 365-day historical spend across all 4,338 evaluated customers (backtest_2.csv).",
        )
        st.metric(
            "High-risk exposure",
            f"${rev['high_risk_monetary']:,.0f}",
            f"{rev['high_risk_share_of_monetary']:.1%} of total",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Medium-risk exposure",
            f"${rev['medium_risk_monetary']:,.0f}",
            f"{rev['medium_risk_monetary'] / rev['total_monetary_365d']:.1%} of total" if rev["total_monetary_365d"] else "0%",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "High-value at risk",
            f"{rev['high_value_at_risk_customers']:,}",
            f"${rev['high_value_at_risk_monetary']:,.0f} spend",
            delta_color="off",
            border=True,
            height="stretch",
            help=f"High- and Medium-risk customers with 365d spend ≥ ${rev['value_threshold']:,.0f}.",
        )

    c1, c2 = st.columns(2)
    with c1.card(
        "Revenue exposure by risk segment",
        icon=":material/bar_chart:",
        caption="365-day historical spend per risk tier",
    ):
        st.echarts_chart(
            revenue_exposure_bar_option(risk_sum),
            height=290,
            alt="Horizontal bar chart showing historical 365-day spend for High, Medium, and Low Risk segments.",
        )

    with c2.card(
        "Segment concentration matrix",
        icon=":material/bubble_chart:",
        caption="Average churn probability vs average 365d spend (bubble size = customer count)",
    ):
        st.echarts_chart(
            segment_bubble_option(df),
            height=290,
            alt="Bubble chart comparing customer segments by average churn probability and average 365-day spend.",
        )

    with st.card(
        "Exposure breakdown table",
        icon=":material/table_view:",
        caption="Transparent documentation of observation-window values",
    ):
        st.dataframe(
            risk_sum,
            hide_index=True,
            column_config={
                "risk_category": "Risk category",
                "customers": st.column_config.NumberColumn("Customers", format="%d"),
                "customer_share": st.column_config.NumberColumn("Customer share", format="percent"),
                "avg_predicted_churn": st.column_config.NumberColumn("Avg pred. churn", format="percent"),
                "actual_churn_rate": st.column_config.NumberColumn("Actual churn", format="percent"),
                "monetary_365d": st.column_config.NumberColumn("365d monetary", format="$%,.2f"),
                "revenue_share": st.column_config.NumberColumn("Revenue share", format="percent"),
                "avg_monetary": st.column_config.NumberColumn("Avg monetary", format="$%,.2f"),
                "last90_spend": st.column_config.NumberColumn("Last 90d spend", format="$%,.2f"),
                "high_value_customers": st.column_config.NumberColumn("High-value count", format="%d"),
            },
            alt="Historical revenue exposure and churn statistics aggregated by risk category.",
        )

    # Interactive Business Scenario ROI Calculator
    st.subheader("Interactive retention scenario calculator", icon=":material/calculate:")
    st.warning(
        "All outputs below are **scenario-based estimates** derived from your editable assumptions. "
        "They do not represent actual or guaranteed business outcomes.",
        icon=":material/info:",
    )

    sc_left, sc_right = st.columns([2, 3])
    with sc_left.container(border=True):
        pool_choice = st.selectbox(
            "Target customer pool",
            options=[
                "High Risk + High Value",
                "All High Risk",
                "High & Medium Risk + High Value",
                "All At-Risk (High + Medium)",
                "Baseline Positive-EV Cohort",
            ],
            index=2,
            key="ri_pool_choice",
        )
        if pool_choice == "High Risk + High Value":
            pool_df = df[(df["risk_category"] == "High Risk") & (df["value_tier"] == "High Value")]
        elif pool_choice == "All High Risk":
            pool_df = df[df["risk_category"] == "High Risk"]
        elif pool_choice == "High & Medium Risk + High Value":
            pool_df = df[df["risk_category"].isin(["High Risk", "Medium Risk"]) & (df["value_tier"] == "High Value")]
        elif pool_choice == "All At-Risk (High + Medium)":
            pool_df = df[df["risk_category"].isin(["High Risk", "Medium Risk"])]
        else:
            pool_df = df[df["expected_value"] > 0]

        val_basis = st.segmented_control(
            "Customer value basis",
            options=["365d monetary", "90d spend", "Custom"],
            default="90d spend",
            required=True,
            key="ri_value_basis",
        )
        if val_basis == "365d monetary":
            avg_val = float(pool_df["monetary"].mean()) if len(pool_df) else 0.0
            st.caption(f"Pool mean 365-day monetary value: **${avg_val:,.2f}**")
        elif val_basis == "90d spend":
            avg_val = float(pool_df["last90_spend"].mean()) if len(pool_df) else 0.0
            st.caption(f"Pool mean 90-day pre-cutoff spend: **${avg_val:,.2f}**")
        else:
            avg_val = st.number_input(
                "Estimated value per retained customer ($)",
                min_value=0.0,
                value=500.0,
                step=25.0,
                key="ri_custom_value",
            )

        resp_rate = st.slider(
            "Expected campaign response rate",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            key="scenario_response_rate",
        )
        succ_rate = st.slider(
            "Expected retention success rate (among responders)",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            key="scenario_success_rate",
        )
        cost_each = st.number_input(
            "Campaign cost per customer ($)",
            min_value=0.0,
            step=1.0,
            key="scenario_cost_per_customer",
        )
        margin = st.slider(
            "Gross margin applied to preserved revenue",
            min_value=0.05,
            max_value=1.0,
            step=0.05,
            key="scenario_gross_margin",
            help="Pipeline baseline uses 30%. Set to 100% to evaluate top-line revenue preserved.",
        )

    scenario = compute_scenario_roi(
        selected_customers=len(pool_df),
        avg_customer_value=avg_val,
        response_rate=resp_rate,
        retention_success_rate=succ_rate,
        cost_per_customer=cost_each,
        gross_margin=margin,
    )

    with sc_right:
        with st.grid(3, gap="small"):
            st.metric("Customers targeted", f"{scenario['selected_customers']:,}", border=True, height="stretch")
            st.metric("Est. retained customers", f"{scenario['estimated_retained_customers']:,.1f}", border=True, height="stretch")
            st.metric("Est. revenue preserved", f"${scenario['estimated_revenue_preserved']:,.0f}", border=True, height="stretch")
            st.metric("Est. campaign cost", f"${scenario['estimated_campaign_cost']:,.0f}", border=True, height="stretch")
            st.metric("Est. net benefit", f"${scenario['estimated_net_benefit']:,.0f}", border=True, height="stretch")
            roi_display = f"{scenario['estimated_roi_pct']:,.1f}%" if scenario["estimated_roi_pct"] is not None else "N/A (cost = $0)"
            st.metric(
                "Est. ROI",
                roi_display,
                border=True,
                height="stretch",
                help="ROI = ((Estimated Benefit − Campaign Cost) / Campaign Cost) × 100.",
            )

        with st.card(
            "Scenario financial breakdown (estimated)",
            icon=":material/analytics:",
            caption="Revenue preserved vs margin-adjusted benefit, cost, and net benefit",
        ):
            st.echarts_chart(
                scenario_breakdown_option(scenario),
                height=265,
                alt="Bar chart comparing estimated revenue preserved, margin-adjusted benefit, campaign cost, and net benefit.",
            )

    with st.expander("How these calculations work (formulas & assumptions)", icon=":material/help:"):
        st.markdown(
            "- **Revenue at Risk (365d):** `Sum of 365-day monetary value for High- and Medium-Risk customers` (historical spend exposure, not guaranteed loss).\n"
            "- **Estimated Retained Customers:** `Selected Customers × Response Rate × Retention Success Rate`\n"
            "- **Estimated Revenue Preserved:** `Estimated Retained Customers × Avg Customer Value`\n"
            "- **Estimated Benefit (Margin-Adjusted):** `Estimated Revenue Preserved × Gross Margin`\n"
            "- **Estimated Campaign Cost:** `Selected Customers × Cost per Customer`\n"
            "- **Estimated Net Benefit:** `Estimated Benefit − Estimated Campaign Cost`\n"
            "- **Estimated ROI (%):** `((Estimated Benefit − Campaign Cost) / Campaign Cost) × 100` (displays `N/A` when campaign cost is `$0`)."
        )


# ---------------------------------------------------------------------------
# Phase 1 Preserved Views (to be deepened in Phase 2)
# ---------------------------------------------------------------------------


def page_retention_strategies() -> None:
    raw = get_raw_data()
    df = _get_enriched()
    policy_df, selected = compute_policy_comparison(
        df,
        cost=DEFAULT_COST,
        save_rate=DEFAULT_SAVE_RATE,
        margin=DEFAULT_MARGIN,
        budget_pct=DEFAULT_BUDGET_PCT,
    )

    st.title("Retention strategies & campaign planning", icon=":material/campaign:", anchor=False)
    st.caption(
        "Prioritize who to contact first using churn risk, customer value, frequency, and recency. "
        "Suggested campaigns are business playbooks, not proven causal interventions."
    )

    # Configurable strategy playbook & priority weights
    with st.expander("Configure priority weights & segment playbooks", icon=":material/tune:"):
        w1, w2, w3 = st.columns(3)
        w1.slider("Churn probability weight", 0, 100, key="w_prob")
        w2.slider("Monetary value weight", 0, 100, key="w_val")
        w3.slider("Purchase frequency weight", 0, 100, key="w_freq")
        w_sum = max(1, st.session_state.w_prob + st.session_state.w_val + st.session_state.w_freq)
        st.caption(
            "**Priority Score formula (percentile-rank normalized 0–100):** "
            f"`100 × ({st.session_state.w_prob/w_sum:.0%} × PctRank(Churn Prob) + "
            f"{st.session_state.w_val/w_sum:.0%} × PctRank(365d Monetary) + "
            f"{st.session_state.w_freq/w_sum:.0%} × PctRank(Frequency))`"
        )

        base_matrix = pd.DataFrame(
            [
                {
                    "risk_category": r,
                    "value_tier": v,
                    "suggested_action": DEFAULT_ACTION_MAP[(r, v)],
                    "est_unit_cost": float(DEFAULT_COST_MAP[DEFAULT_ACTION_MAP[(r, v)]]),
                }
                for (r, v) in DEFAULT_ACTION_MAP
            ]
        )
        edited_matrix = st.data_editor(
            base_matrix,
            key="strategy_matrix_editor",
            hide_index=True,
            disabled=["risk_category", "value_tier"],
            column_config={
                "risk_category": "Risk tier",
                "value_tier": "Value tier",
                "suggested_action": st.column_config.TextColumn("Suggested campaign"),
                "est_unit_cost": st.column_config.NumberColumn("Est. cost / customer ($)", min_value=0.0, format="$%.2f"),
            },
            alt="Editable mapping of customer segments to suggested retention campaigns and unit costs.",
        )
        new_actions = {
            (row.risk_category, row.value_tier): str(row.suggested_action)
            for row in edited_matrix.itertuples()
        }
        new_costs = {
            str(row.suggested_action): float(row.est_unit_cost)
            for row in edited_matrix.itertuples()
        }
        st.session_state["strategy_action_map"] = new_actions
        st.session_state["strategy_cost_map"] = new_costs
        df = _get_enriched()

    # Campaign Planning Table
    st.subheader("Prioritized campaign planning table", icon=":material/format_list_numbered:")
    pf1, pf2, pf3, pf4 = st.columns([2, 2, 2, 1])
    camp_risks = pf1.pills(
        "Filter risk tiers",
        RISK_ORDER,
        default=RISK_ORDER,
        selection_mode="multi",
        key="rs_risk_filter",
    )
    camp_vals = pf2.pills(
        "Filter value tiers",
        ["High Value", "Standard Value"],
        default=["High Value", "Standard Value"],
        selection_mode="multi",
        key="rs_val_filter",
    )
    min_camp_prob = pf3.slider(
        "Min churn probability",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.05,
        key="rs_min_prob",
    )
    top_n = pf4.number_input(
        "Max rows shown",
        min_value=25,
        max_value=len(df),
        value=min(250, len(df)),
        step=25,
        key="rs_top_n",
    )

    camp_df = df.copy()
    if camp_risks:
        camp_df = camp_df[camp_df["risk_category"].isin(camp_risks)]
    if camp_vals:
        camp_df = camp_df[camp_df["value_tier"].isin(camp_vals)]
    camp_df = camp_df[camp_df["ml_probability"] >= min_camp_prob]
    camp_df = camp_df.sort_values("priority_score", ascending=False).head(int(top_n)).reset_index(drop=True)

    camp_cols = [
        "customer_id",
        "risk_category",
        "value_tier",
        "monetary",
        "priority_score",
        "recommended_action",
        "est_campaign_cost",
        "ml_probability",
    ]
    if camp_df.empty:
        st.info("No customers match the selected campaign filters.")
    else:
        camp_disp = camp_df[camp_cols].copy()
        camp_disp["ml_probability"] = camp_disp["ml_probability"] * 100.0
        st.caption("Select specific rows below to export a targeted outreach list, or export the full visible cohort.")
        sel_evt = st.dataframe(
            camp_disp,
            hide_index=True,
            height=360,
            on_select="rerun",
            selection_mode="multi-row",
            key="rs_campaign_table",
            column_config={
                "customer_id": st.column_config.NumberColumn("Customer ID", format="%d", pinned=True),
                "risk_category": "Risk level",
                "value_tier": "Value tier",
                "monetary": st.column_config.NumberColumn("365d value", format="$%,.2f"),
                "priority_score": st.column_config.ProgressColumn("Priority score", min_value=0.0, max_value=100.0, format="%.1f"),
                "recommended_action": "Suggested campaign",
                "est_campaign_cost": st.column_config.NumberColumn("Est. cost", format="$%.2f"),
                "ml_probability": st.column_config.ProgressColumn("Churn prob.", min_value=0.0, max_value=100.0, format="%.1f%%"),
            },
            alt="Prioritized customer retention campaign planning table with multi-row selection.",
        )

        picked_idx = sel_evt.selection.rows if sel_evt and sel_evt.selection else []
        export_df = camp_df.iloc[picked_idx] if picked_idx else camp_df
        total_est_cost = float(export_df["est_campaign_cost"].sum())

        k1, k2, k3, k4 = st.columns([1, 1, 1, 1], vertical_alignment="bottom")
        k1.metric("Customers in export", f"{len(export_df):,}", border=True)
        k2.metric("Est. campaign cost", f"${total_est_cost:,.2f}", border=True)
        k3.metric("Avg priority score", f"{export_df['priority_score'].mean():.1f}", border=True)
        k4.download_button(
            "Export campaign CSV" if not picked_idx else f"Export {len(picked_idx)} selected",
            data=dataframe_to_csv_bytes(
                export_df[
                    [
                        "customer_id",
                        "risk_category",
                        "value_tier",
                        "customer_segment",
                        "monetary",
                        "last90_spend",
                        "recency",
                        "frequency",
                        "ml_probability",
                        "priority_score",
                        "recommended_action",
                        "est_campaign_cost",
                    ]
                ]
            ),
            file_name=f"retensa_campaign_plan_{date.today().isoformat()}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    # Preserved Baseline Policy Comparison (matches outputs/retention_results.csv to 0.0)
    st.subheader("Baseline policy benchmark (pipeline outputs)", icon=":material/compare_arrows:")
    st.caption(
        "Reproduces outputs/retention_results.csv exactly: 25% save rate, 30% gross margin, "
        "$15 offer cost, 20% budget cap (867 customers)."
    )
    b1, b2 = st.columns([3, 2])
    with b1.card("Expected vs simulated net profit"):
        st.echarts_chart(
            policy_comparison_option(policy_df),
            height=275,
            alt="Grouped bar chart comparing expected and simulated net profit across Heuristic, Churn Only, and Expected Value policies.",
        )
    with b2.card("Benchmark summary"):
        st.dataframe(
            policy_df,
            hide_index=True,
            column_config={
                "Expected Net Profit": st.column_config.NumberColumn(format="$%,.2f"),
                "Simulated Net Profit": st.column_config.NumberColumn(format="$%,.2f"),
                "Average Predicted Churn": st.column_config.NumberColumn(format="percent"),
                "Campaign Cost": st.column_config.NumberColumn(format="$%,.2f"),
            },
            alt="Baseline retention policy evaluation matching outputs/retention_results.csv.",
        )
        best = policy_df.loc[policy_df["Simulated Net Profit"].idxmax()]
        st.success(
            f"Best policy: **{best['Policy']}** (simulated net profit: ${best['Simulated Net Profit']:,.2f})",
            icon=":material/check_circle:",
        )

    # Preserved downloads for all three baseline target files
    st.caption("Download preserved pipeline target lists:")
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Expected Value list (746)",
        data=dataframe_to_csv_bytes(raw["targets_ev"]),
        file_name="targets_expected_value.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
    d2.download_button(
        "Heuristic list (867)",
        data=dataframe_to_csv_bytes(raw["targets_heuristic"]),
        file_name="targets_heuristic.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
    d3.download_button(
        "Churn Only list (867)",
        data=dataframe_to_csv_bytes(raw["targets_churn_only"]),
        file_name="targets_churn_only.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )


def page_model_intelligence() -> None:
    st.title("Model intelligence", icon=":material/psychology:", anchor=False)
    st.caption(
        "Technical evaluation for analysts on the June 2011 out-of-time cohort (4,338 customers). "
        "Reproduces src/model_training.py verbatim without altering model selection."
    )

    cls_t = st.slider(
        "Classification threshold (affects Accuracy, Precision, Recall, F1, and Confusion Matrix)",
        min_value=0.10,
        max_value=0.90,
        step=0.05,
        key="cls_threshold",
    )
    diag = get_diagnostics(cls_t)
    metrics_df = diag["metrics_table"]
    lr_row = metrics_df[metrics_df["Model"] == "Logistic Regression"].iloc[0]

    st.badge(
        f"Exact reproduction vs predictions.csv · max abs diff: {diag['max_prob_diff']:.1e}",
        icon=":material/verified:",
        color="green",
    )

    with st.grid(4, gap="medium"):
        st.metric("LR ROC-AUC", f"{lr_row['ROC-AUC']:.4f}", border=True, height="stretch")
        st.metric("LR PR-AUC", f"{lr_row['PR-AUC']:.4f}", border=True, height="stretch")
        st.metric("LR Brier Score", f"{lr_row['Brier Score']:.4f}", border=True, height="stretch", help="Lower is better (0.00 = perfect probability calibration).")
        st.metric("LR F1-Score", f"{lr_row['F1-Score']:.4f}", f"Threshold {cls_t:.2f}", delta_color="off", border=True, height="stretch")

    st.info(
        f"Because **{diag['base_churn_rate']:.1%}** of evaluated customers actually churned, "
        "a trivial classifier predicting 'everyone churns' would achieve the same accuracy with zero ranking skill. "
        "Use **ROC-AUC**, **PR-AUC**, and **Brier Score** alongside business value metrics rather than accuracy alone.",
        title="Why accuracy alone is insufficient for churn prediction",
        icon=":material/info:",
    )

    with st.expander("What does this metric mean? (plain-English guide)", icon=":material/help:"):
        st.markdown(
            "- **Model setup:** *Recency Baseline* uses `clip(recency / 180, 0.01, 0.99)`. "
            "*Logistic Regression* (`StandardScaler` + `LogisticRegression(C=1.0)`) uses `log1p`-transformed "
            "`recency`, `frequency`, `monetary`, `total_qty`, and `avg_order`, trained on March 2011 and evaluated out-of-time on June 2011.\n"
            "- **Accuracy:** Share of all customers classified correctly (churned or retained) at the chosen threshold.\n"
            "- **Precision:** Of customers predicted to churn, what fraction actually churned?\n"
            "- **Recall:** Of customers who actually churned, what fraction did the model identify?\n"
            "- **F1-Score:** Harmonic mean of Precision and Recall (balances false alarms and missed churners).\n"
            "- **ROC-AUC:** How well the model separates churned from retained customers across all thresholds (`0.50` = random, `1.00` = perfect).\n"
            "- **PR-AUC:** Area under the Precision–Recall curve; focuses directly on finding true churners.\n"
            "- **Brier Score:** Average squared error of predicted probabilities (**lower is better**; `0.00` = perfect probabilities).\n"
            "- **Calibration:** Checks whether customers given a 70% churn probability actually churn about 70% of the time."
        )

    c1, c2 = st.columns([3, 2])
    with c1.card("Model comparison metrics", icon=":material/bar_chart:"):
        st.echarts_chart(
            model_metrics_grouped_option(metrics_df),
            height=290,
            alt="Grouped bar chart comparing Recency Baseline and Logistic Regression across ranking, classification, and calibration metrics.",
        )
    with c2.card("Evaluation table", icon=":material/table_chart:"):
        st.dataframe(
            metrics_df,
            hide_index=True,
            column_config={
                c: st.column_config.NumberColumn(format="%.4f")
                for c in ["ROC-AUC", "PR-AUC", "Brier Score", "Accuracy", "Precision", "Recall", "F1-Score"]
            },
            alt="Full metric comparison between Recency Baseline and Logistic Regression.",
        )
        cm = diag["confusion_matrix_ml"]
        st.caption(
            f"LR Confusion Matrix @ {cls_t:.2f}: TN={int(cm[0,0]):,}, FP={int(cm[0,1]):,}, "
            f"FN={int(cm[1,0]):,}, TP={int(cm[1,1]):,}"
        )

    c3, c4 = st.columns(2)
    with c3.card("ROC curve", icon=":material/show_chart:", caption="True positive rate vs false positive rate"):
        st.echarts_chart(
            curve_comparison_option(
                diag["roc_ml"], diag["roc_base"],
                x_col="fpr", y_col="tpr",
                x_name="False positive rate", y_name="True positive rate",
                diagonal=True,
            ),
            height=290,
            alt="ROC curve comparing Logistic Regression and Recency Baseline against a random diagonal.",
        )
    with c4.card("Precision–recall curve", icon=":material/show_chart:", caption="Precision vs recall across thresholds"):
        st.echarts_chart(
            curve_comparison_option(
                diag["pr_ml"], diag["pr_base"],
                x_col="recall", y_col="precision",
                x_name="Recall", y_name="Precision",
                baseline_h=diag["base_churn_rate"],
            ),
            height=290,
            alt="Precision-recall curve comparing Logistic Regression and Recency Baseline against base churn prevalence.",
        )

    c5, c6 = st.columns(2)
    with c5.card("Calibration curve (reliability diagram)", icon=":material/linear_scale:", caption="10 quantile bins — closer to diagonal is better"):
        st.echarts_chart(
            curve_comparison_option(
                diag["calibration_ml"], diag["calibration_base"],
                x_col="predicted", y_col="actual",
                x_name="Mean predicted churn prob.", y_name="Observed churn rate",
                diagonal=True,
            ),
            height=290,
            alt="Calibration reliability curve comparing predicted churn probabilities with actual churn rates.",
        )
    with c6.card("Confusion matrix (Logistic Regression)", icon=":material/grid_view:", caption=f"Classification threshold = {cls_t:.2f}"):
        st.echarts_chart(
            confusion_matrix_option(diag["confusion_matrix_ml"]),
            height=290,
            alt=f"Confusion matrix heatmap for Logistic Regression at threshold {cls_t:.2f}.",
        )

    with st.card(
        "Standardized feature coefficients (Logistic Regression)",
        icon=":material/leaderboard:",
        caption="Correlation signal on log1p-transformed standardized inputs — does NOT prove causation",
    ):
        st.echarts_chart(
            feature_coefficients_option(diag["coefficients"]),
            height=250,
            alt="Horizontal bar chart of standardized Logistic Regression coefficients for the 5 RFM-derived model features.",
        )
        st.caption(
            "Positive values indicate higher modeled churn odds when the feature increases (holding other features constant); "
            "negative values indicate lower churn odds. Note: correlated features (`monetary`, `total_qty`, `avg_order`, `frequency`) "
            "can trade off magnitude, so coefficients reflect statistical association inside this training window, not causal levers."
        )

    chart_path = OUTPUT_DIR / "calibration.png"
    if chart_path.exists():
        with st.expander("View original saved calibration image (outputs/calibration.png)", icon=":material/image:"):
            st.image(
                str(chart_path),
                alt="Original static calibration plot generated by src/model_training.py.",
            )


def page_backtesting() -> None:
    bt = get_backtest_summary()
    df = _get_enriched()
    risk_sum = compute_risk_summary(df)

    st.title("Historical backtesting", icon=":material/history:", anchor=False)
    st.caption(
        "Walk-forward historical validation using 365-day observation windows and 90-day forward churn windows. "
        "This is historical backtesting — NOT live or real-time production scoring."
    )

    st.info(
        "Historical backtesting evaluates model performance using past customer data and future outcomes "
        "relative to each historical cutoff. **This is not a live prediction system.**",
        icon=":material/info:",
    )

    m_row = bt[bt["Backtest"] == "March 2011"].iloc[0]
    j_row = bt[bt["Backtest"] == "June 2011"].iloc[0]
    raw_bt = get_raw_data()
    overlap_n = int(raw_bt["backtest_1"]["customer_id"].isin(raw_bt["backtest_2"]["customer_id"]).sum())

    with st.grid(4, gap="medium"):
        st.metric("Combined snapshots", f"{int(m_row['Customers'] + j_row['Customers']):,}", f"{overlap_n:,} customers in both", delta_color="off", border=True, height="stretch")
        st.metric("March 2011 churn", f"{m_row['Actual Churn Rate']:.2%}", f"{int(m_row['Customers']):,} customers", delta_color="off", border=True, height="stretch")
        st.metric("June 2011 churn", f"{j_row['Actual Churn Rate']:.2%}", f"{int(j_row['Customers']):,} customers", delta_color="off", border=True, height="stretch")
        st.metric("June 2011 ML ROC-AUC", f"{j_row['ML ROC-AUC']:.4f}", f"vs {j_row['Baseline ROC-AUC']:.4f} baseline", delta_color="off", border=True, height="stretch")

    c1, c2 = st.columns(2)
    with c1.card("Cohort volume & churn rate comparison", icon=":material/bar_chart:"):
        st.echarts_chart(
            backtest_comparison_option(bt),
            height=290,
            alt="Stacked bar and line chart comparing retained customers, churned customers, and churn rates across March and June 2011.",
        )
    with c2.card("Risk segment validation (June 2011)", icon=":material/verified:", caption="Predicted churn vs observed 90-day churn by tier"):
        st.echarts_chart(
            risk_actual_churn_option(risk_sum),
            height=290,
            alt="Grouped bar chart comparing average predicted churn probability against observed churn rates for High, Medium, and Low Risk segments.",
        )

    with st.card("June 2011 risk tier validation table", icon=":material/fact_check:"):
        st.dataframe(
            risk_sum[["risk_category", "customers", "customer_share", "avg_predicted_churn", "actual_churn_rate", "monetary_365d"]],
            hide_index=True,
            column_config={
                "risk_category": "Risk tier",
                "customers": st.column_config.NumberColumn("Customers", format="%d"),
                "customer_share": st.column_config.NumberColumn("Share", format="percent"),
                "avg_predicted_churn": st.column_config.NumberColumn("Avg predicted churn", format="percent"),
                "actual_churn_rate": st.column_config.NumberColumn("Actual 90d churn", format="percent"),
                "monetary_365d": st.column_config.NumberColumn("365d monetary", format="$%,.2f"),
            },
            alt="Predicted versus actual 90-day churn rate across risk tiers on the June 2011 cohort.",
        )

    with st.card("Rolling window design (zero target leakage)", icon=":material/date_range:"):
        st.table(
            {
                "March 2011 (Training snapshot)": "Observation window: 2010-03-01 → 2011-03-01 (365d) · Churn label window: 2011-03-01 → 2011-05-30 (90d) · 4,276 customers",
                "June 2011 (Out-of-time evaluation)": "Observation window: 2010-06-01 → 2011-06-01 (365d) · Churn label window: 2011-06-01 → 2011-08-30 (90d) · 4,338 customers",
                "Snapshot overlap note": f"{overlap_n:,} customers appear in both rolling cutoffs; 8,614 is total snapshot rows, not unique individuals.",
            },
            border="horizontal",
            alt="Rolling observation and churn-label windows preventing target leakage.",
        )

    with st.card("Detailed backtesting comparison", icon=":material/table_chart:"):
        st.dataframe(
            bt,
            hide_index=True,
            column_config={
                "Customers": st.column_config.NumberColumn(format="%d"),
                "Churned": st.column_config.NumberColumn(format="%d"),
                "Retained": st.column_config.NumberColumn(format="%d"),
                "Actual Churn Rate": st.column_config.NumberColumn(format="percent"),
                "Predicted Churn (ML)": st.column_config.NumberColumn(format="percent"),
                "Baseline ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                "Baseline PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                "Baseline Brier": st.column_config.NumberColumn(format="%.4f"),
                "ML ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                "ML PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                "ML Brier": st.column_config.NumberColumn(format="%.4f"),
                "Total 365d Monetary": st.column_config.NumberColumn(format="$%,.2f"),
                "Median Recency (days)": st.column_config.NumberColumn(format="%.1f"),
                "Median Frequency": st.column_config.NumberColumn(format="%.1f"),
            },
            alt="Comparison table of March 2011 training snapshot and June 2011 out-of-time evaluation metrics.",
        )
        st.caption(
            "Note: March 2011 is the model's training snapshot, so out-of-time ML metrics are intentionally blank rather than overstated with in-sample scores."
        )

    st.warning(
        "**Data & cancellation matching limitations:** "
        "`src/backtesting.py` pairs cancelled invoices (`C*`) to their original invoice numbers inside each window, "
        "whereas `src/data_cleaning.py` removes `C*` rows directly without removing paired original orders and parses dates with `dayfirst=True`. "
        "Small spend reconciliation differences between `clean_transactions.csv` and `backtest_*.csv` stem from this existing pipeline behavior. "
        "All results reflect historical 2009–2011 retail data and should not be interpreted as live production performance.",
        title="Historical backtesting disclosures",
        icon=":material/warning:",
    )


def page_reports_exports() -> None:
    raw = get_raw_data()
    df = _get_enriched()
    diagnostics = get_diagnostics(0.50)

    # Current scenario state from session (mirrors Revenue Intelligence assumptions)
    hv_at_risk = df[df["risk_category"].isin(["High Risk", "Medium Risk"]) & (df["value_tier"] == "High Value")]
    scenario = compute_scenario_roi(
        selected_customers=len(hv_at_risk),
        avg_customer_value=float(hv_at_risk["last90_spend"].mean()) if len(hv_at_risk) else 0.0,
        response_rate=st.session_state.scenario_response_rate,
        retention_success_rate=st.session_state.scenario_success_rate,
        cost_per_customer=st.session_state.scenario_cost_per_customer,
        gross_margin=st.session_state.scenario_gross_margin,
    )

    rep_date = date.today().isoformat()
    reports = build_reports(
        df,
        raw,
        diagnostics,
        scenario,
        high_threshold=st.session_state.high_risk_threshold,
        medium_threshold=st.session_state.medium_risk_threshold,
        value_quantile=st.session_state.value_quantile,
        report_date=rep_date,
    )

    st.title("Reports & data export center", icon=":material/description:", anchor=False)
    st.caption(
        f"UTF-8 CSV exports (no index columns, full numeric precision) and a multi-sheet Excel workbook. "
        f"Report date: {rep_date}."
    )

    # Complete Excel workbook download
    excel_bytes = build_excel_workbook(
        reports,
        high_threshold=st.session_state.high_risk_threshold,
        medium_threshold=st.session_state.medium_risk_threshold,
        value_quantile=st.session_state.value_quantile,
        report_date=rep_date,
    )
    with st.card(
        "Complete Excel report workbook",
        icon=":material/table_view:",
        caption="All 6 reports plus Assumptions & Notes in separate formatted sheets",
    ):
        st.download_button(
            "Download complete Excel workbook (.xlsx)",
            data=excel_bytes,
            file_name=f"retensa_complete_report_{rep_date}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            icon=":material/download:",
        )

    catalog = [
        (
            "executive_business_report",
            "1. Executive business report",
            "Overall customer counts, churn summary, revenue exposure, and automated observations.",
        ),
        (
            "customer_risk_report",
            "2. Customer risk report",
            "Customer ID, churn probability, risk category, RFM metrics, and recommended actions.",
        ),
        (
            "retention_campaign_report",
            "3. Retention campaign report",
            "Prioritized customer list with priority scores, segments, campaigns, and unit costs.",
        ),
        (
            "model_performance_report",
            "4. Model performance report",
            "Evaluation metrics, classification threshold, and March/June 2011 backtesting rows.",
        ),
        (
            "revenue_intelligence_report",
            "5. Revenue intelligence report",
            "Revenue exposure by risk category plus active scenario calculator assumptions and ROI.",
        ),
        (
            "data_quality_report",
            "6. Data quality report",
            "Original and cleaned row counts, removals, duplicates, revenue totals, and wholesale flags.",
        ),
    ]

    cols = st.columns(2)
    for idx, (key, title, desc) in enumerate(catalog):
        rep_df = reports[key]
        with cols[idx % 2].card(title, caption=f"{len(rep_df):,} rows · {len(rep_df.columns)} columns"):
            st.caption(desc)
            st.download_button(
                "Download CSV",
                data=dataframe_to_csv_bytes(rep_df),
                file_name=f"retensa_{key}_{rep_date}.csv",
                mime="text/csv",
                icon=":material/download:",
                key=f"dl_{key}",
            )
            with st.expander("Preview first 10 rows", icon=":material/preview:"):
                preview_df = rep_df.head(10).copy()
                if "value" in preview_df.columns and preview_df["value"].dtype == "object":
                    preview_df["value"] = preview_df["value"].astype(str)
                st.dataframe(
                    preview_df,
                    hide_index=True,
                    alt=f"Preview of {title}.",
                )


def page_data_quality() -> None:
    raw = get_raw_data()
    dq = raw["data_quality"]
    cust = raw["customer_data"]
    tx = raw["transactions"]
    dq_map = dict(zip(dq["metric"], dq["value"]))
    removed_total = int(dq_map.get("Original rows", 0) - dq_map.get("Final clean rows", 0))
    tx_min = tx["invoicedate"].min().date()
    tx_max = tx["invoicedate"].max().date()
    n_countries = int(tx["country"].nunique())

    st.title("Data quality & platform methodology", icon=":material/fact_check:", anchor=False)
    st.caption(
        f"Online Retail II cleaned dataset · Date range: {tx_min} to {tx_max} · "
        f"{n_countries} countries · {removed_total:,} total rows removed during cleaning."
    )

    with st.grid(4, gap="medium"):
        st.metric("Original rows", f"{int(dq_map.get('Original rows', 0)):,}", border=True, height="stretch")
        st.metric("Final clean rows", f"{int(dq_map.get('Final clean rows', 0)):,}", f"{removed_total:,} removed", delta_color="off", border=True, height="stretch")
        st.metric("Unique customers", f"{int(dq_map.get('Unique customers', 0)):,}", f"{int(dq_map.get('Wholesale customers flagged', 0))} wholesale flagged", delta_color="off", border=True, height="stretch")
        st.metric("Clean revenue", f"${dq_map.get('Clean revenue', 0):,.2f}", "Raw file has no currency symbol", delta_color="off", border=True, height="stretch")

    c1, c2 = st.columns([3, 2])
    with c1.card("Transaction cleaning funnel", icon=":material/filter_alt:"):
        st.echarts_chart(
            data_quality_funnel_option(dq),
            height=270,
            alt="Horizontal bar chart showing transaction row counts remaining after each cleaning step.",
        )
    with c2.card("Cleaning metrics table", icon=":material/table_chart:"):
        st.dataframe(
            dq,
            hide_index=True,
            height=270,
            column_config={"value": st.column_config.NumberColumn("Value", format="%,.2f")},
            alt="Full data quality report metrics from outputs/data_quality_report.csv.",
        )

    with st.card("What each cleaning step does (plain English)", icon=":material/menu_book:"):
        st.table(
            {
                "Missing customer IDs (243,007 removed)": "Drops rows without a customer ID because customer-level churn cannot be tracked anonymously.",
                "Cancelled invoices (18,744 removed)": "Removes credit/cancellation rows starting with 'C'. Note: src/backtesting.py also removes the paired original invoice inside each window.",
                "Invalid qty / price (71 removed)": "Removes non-positive quantities or unit prices so only valid sales remain.",
                "Missing invoice dates (0 removed)": "Checks and removes unparseable timestamps so observation cutoffs stay accurate.",
                "Exact duplicates (26,124 removed)": "Deduplicates identical transaction lines to avoid double-counting revenue.",
                "Wholesale flagging (59 flagged)": "Flags accounts at or above the 99th percentile of full-dataset quantity for business awareness.",
            },
            border="horizontal",
            alt="Plain-English explanation of every data cleaning rule and row count removed.",
        )

    with st.card("Project methodology (end-to-end pipeline)", icon=":material/route:"):
        st.table(
            {
                "1. Data collection": "Reads Online Retail II Excel sheets from data/online_retail_II.xlsx.",
                "2. Data cleaning": "src/data_cleaning.py produces clean_transactions.csv, customer_data.csv, and data_quality_report.csv.",
                "3. Feature engineering": "src/backtesting.py builds strictly historical 365-day RFM features (recency, frequency, monetary, total_qty, avg_order).",
                "4. Model training": "src/model_training.py fits StandardScaler + LogisticRegression on log1p-transformed March 2011 features.",
                "5. Prediction": "Generates out-of-time 90-day churn probabilities for June 2011 in outputs/predictions.csv.",
                "6. Historical backtesting": "Evaluates performance across March 2011 (training) and June 2011 (test) cutoffs with leakage checks.",
                "7. Business interpretation": "src/retention_strategy.py and RETENSA translate probabilities into revenue exposure, segments, and prioritized outreach.",
            },
            border="horizontal",
            alt="Seven-step methodology covering the full pipeline from raw data to business decisions.",
        )

    ws = cust[cust["wholesale_flag"] == True].sort_values("total_spend", ascending=False)  # noqa: E712
    with st.card(
        f"Wholesale candidates flagged ({len(ws)} in full dataset)",
        icon=":material/local_shipping:",
        caption="Top 1% of full-dataset total quantity (2009–2011) from outputs/customer_data.csv",
    ):
        st.dataframe(
            ws.head(20),
            hide_index=True,
            column_config={
                "customer_id": st.column_config.NumberColumn("Customer ID", format="%d"),
                "total_spend": st.column_config.NumberColumn("Total spend", format="$%,.2f"),
                "avg_order_value": st.column_config.NumberColumn("Avg order", format="$%,.2f"),
                "total_qty": st.column_config.NumberColumn("Total qty", format="%d"),
            },
            alt="Top 20 wholesale candidate accounts flagged at the 99th percentile of quantity.",
        )

    with st.card("Data transparency & claim boundaries", icon=":material/policy:"):
        st.table(
            {
                "Actual historical business data": "Cleaned Online Retail II transactions (2009-12-01 to 2011-12-09), observed 90-day churn labels, customer RFM totals, and data quality counts.",
                "Model-generated predictions": "Out-of-time June 2011 churn probabilities from Logistic Regression (trained on March 2011) and Recency Baseline.",
                "Estimated revenue exposure": "Historical 365-day monetary spend of High/Medium-risk customers — NOT guaranteed lost future revenue.",
                "Simulated campaign outcomes": "ROI calculator and policy benchmark profit figures based on editable response, save-rate, margin, and unit-cost assumptions.",
                "Actual retention results": "Not present in this historical dataset; real uplift requires controlled post-campaign measurement (e.g. A/B holdout).",
            },
            border="horizontal",
            alt="Matrix distinguishing actual historical data, model predictions, revenue exposure, simulated scenarios, and actual retention outcomes.",
        )

    st.caption(
        "Churn definition preserved from src/backtesting.py: a customer active in the preceding 365-day observation window "
        "is labeled churned if they place no valid positive, uncancelled order in the following 90 days. "
        "Online Retail II carries no currency unit in the raw Excel file; `$` formatting is retained from the existing dashboard."
    )


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

_init_defaults()
try:
    get_raw_data()
except FileNotFoundError as exc:
    st.error(
        f"Required pipeline output file is missing: {exc}\n\n"
        "Run the existing pipeline scripts (`src/data_cleaning.py`, `src/backtesting.py`, "
        "`src/model_training.py`, `src/retention_strategy.py`) before launching the dashboard. "
        "RETENSA does not substitute demo or fabricated data.",
        title="Missing actual project data",
        icon=":material/error:",
    )
    st.stop()

_render_sidebar_controls()

pages = {
    "Analytics": [
        st.Page(page_executive_overview, title="Executive overview", icon=":material/dashboard:", url_path="overview", default=True),
        st.Page(page_customer_intelligence, title="Customer intelligence", icon=":material/group:", url_path="customers"),
        st.Page(page_revenue_intelligence, title="Revenue intelligence", icon=":material/paid:", url_path="revenue"),
    ],
    "Strategy & Reports": [
        st.Page(page_retention_strategies, title="Retention strategies", icon=":material/campaign:", url_path="strategies"),
        st.Page(page_reports_exports, title="Reports & exports", icon=":material/description:", url_path="reports"),
    ],
    "Evaluation & System": [
        st.Page(page_model_intelligence, title="Model intelligence", icon=":material/psychology:", url_path="models"),
        st.Page(page_backtesting, title="Backtesting", icon=":material/history:", url_path="backtesting"),
        st.Page(page_data_quality, title="Data quality & about", icon=":material/fact_check:", url_path="about"),
    ],
}

current_page = st.navigation(pages)
current_page.run()
