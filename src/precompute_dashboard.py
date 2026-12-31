"""Precompute lightweight, reproducible artifacts for the v2.0 Streamlit dashboard.

Does NOT modify any existing pipeline script (data_cleaning.py, backtesting.py,
model_training.py, retention_strategy.py) or change the churn definition.

Run offline whenever upstream pipeline outputs change:
    python src/precompute_dashboard.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"

MODEL_FEATURES = ["recency", "frequency", "monetary", "total_qty", "avg_order"]
SPEND_FEATURES = ["recency", "frequency", "monetary", "total_qty", "avg_order", "last90_spend", "is_wholesale_num"]

TRAIN_CUTOFF = pd.Timestamp("2011-03-01")
EVAL_CUTOFF = pd.Timestamp("2011-06-01")
LAST90_START = EVAL_CUTOFF - pd.Timedelta(days=90)
EVAL_END = EVAL_CUTOFF + pd.Timedelta(days=90)

# Preserved reference assumptions from src/retention_strategy.py
DEFAULT_COST = 15.0
DEFAULT_SAVE_RATE = 0.25
DEFAULT_MARGIN = 0.30
DEFAULT_BUDGET_PCT = 0.20


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def _compute_ece_and_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 30) -> tuple[float, pd.DataFrame]:
    """Quantile-binned calibration table and Expected Calibration Error (ECE)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        edges = np.array([0.0, 1.0])
    edges[0] = 0.0
    edges[-1] = 1.0
    rows = []
    ece = 0.0
    n_total = len(y)
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mean_p = float(p[mask].mean())
        obs_y = float(y[mask].mean())
        abs_err = abs(obs_y - mean_p)
        ece += (cnt / n_total) * abs_err
        rows.append(
            {
                "bin_id": i + 1,
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": cnt,
                "mean_predicted": mean_p,
                "observed_rate": obs_y,
                "abs_gap": abs_err,
            }
        )
    return float(ece), pd.DataFrame(rows)


def _compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index using baseline quantile bin edges."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts = np.histogram(expected, bins=edges)[0].astype(float)
    act_counts = np.histogram(actual, bins=edges)[0].astype(float)
    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1.0), eps, 1.0)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1.0), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def _build_hist_comparison(
    base_vals: np.ndarray,
    comp_vals: np.ndarray,
    comparison: str,
    feature: str,
    base_label: str,
    comp_label: str,
    n_bins: int = 12,
) -> list[dict]:
    """Precompute log1p-scale empirical distribution bins for compact visual comparison."""
    b_log = np.log1p(np.clip(np.asarray(base_vals, dtype=float), 0.0, None))
    c_log = np.log1p(np.clip(np.asarray(comp_vals, dtype=float), 0.0, None))
    lo = float(min(b_log.min(), c_log.min()))
    hi = float(max(b_log.max(), c_log.max()))
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, n_bins + 1)
    b_hist = np.histogram(b_log, bins=edges)[0].astype(float)
    c_hist = np.histogram(c_log, bins=edges)[0].astype(float)
    b_pct = b_hist / max(b_hist.sum(), 1.0)
    c_pct = c_hist / max(c_hist.sum(), 1.0)
    out = []
    for i in range(n_bins):
        orig_lo = float(np.expm1(edges[i]))
        orig_hi = float(np.expm1(edges[i + 1]))
        out.append(
            {
                "comparison": comparison,
                "feature": feature,
                "bin_order": i,
                "bin_label": f"{orig_lo:,.0f}–{orig_hi:,.0f}",
                "base_label": base_label,
                "comp_label": comp_label,
                "base_share": float(b_pct[i]),
                "comp_share": float(c_pct[i]),
            }
        )
    return out


def _add_window_spend(df: pd.DataFrame, tx: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    s90 = cutoff - pd.Timedelta(days=90)
    end90 = cutoff + pd.Timedelta(days=90)
    last90 = tx[(tx["invoicedate"] >= s90) & (tx["invoicedate"] < cutoff)].groupby("customer_id")["revenue"].sum()
    fut90 = tx[(tx["invoicedate"] >= cutoff) & (tx["invoicedate"] < end90)].groupby("customer_id")["revenue"].sum()
    out = df.copy()
    out["last90_spend"] = out["customer_id"].map(last90).fillna(0.0)
    out["future_90d_spend"] = out["customer_id"].map(fut90).fillna(0.0)
    return out


def main() -> None:
    b1 = pd.read_csv(OUT_DIR / "backtest_1.csv")
    b2 = pd.read_csv(OUT_DIR / "backtest_2.csv")
    pred = pd.read_csv(OUT_DIR / "predictions.csv")
    metrics_saved = pd.read_csv(OUT_DIR / "model_metrics.csv")
    dq = pd.read_csv(OUT_DIR / "data_quality_report.csv")
    ret_saved = pd.read_csv(OUT_DIR / "retention_results.csv")
    tx = pd.read_csv(
        OUT_DIR / "clean_transactions.csv",
        usecols=["invoice", "quantity", "invoicedate", "price", "customer_id", "country", "revenue"],
        parse_dates=["invoicedate"],
    )
    tx["customer_id"] = tx["customer_id"].astype("int64")

    # ------------------------------------------------------------------
    # 1. Exact reproduction of Logistic Regression + In-time Validation
    # ------------------------------------------------------------------
    X_tr = np.log1p(b1[MODEL_FEATURES].clip(lower=0)).replace([np.inf, -np.inf], np.nan).fillna(0)
    X_te = np.log1p(b2[MODEL_FEATURES].clip(lower=0)).replace([np.inf, -np.inf], np.nan).fillna(0)
    y_tr = b1["churn"].astype(int).values
    y_te = b2["churn"].astype(int).values

    clf = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=1000))])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_raw = cross_val_predict(clf, X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
    clf.fit(X_tr, y_tr)
    p_raw = clf.predict_proba(X_te)[:, 1]
    base_prob = np.clip(b2["recency"].values / 180.0, 0.01, 0.99)
    max_prob_diff = float(np.max(np.abs(p_raw - pred["ml_probability"].values)))
    assert max_prob_diff < 1e-12, f"Mismatch vs predictions.csv: {max_prob_diff}"

    # ------------------------------------------------------------------
    # 2. Calibration (fitted ONLY on March 2011 OOF — NEVER on test!)
    # ------------------------------------------------------------------
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(oof_raw).reshape(-1, 1), y_tr)
    p_platt = platt.predict_proba(_logit(p_raw).reshape(-1, 1))[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip").fit(oof_raw, y_tr)
    p_iso = iso.predict(p_raw)

    intime_ece, _ = _compute_ece_and_bins(y_tr, oof_raw, n_bins=30)
    raw_ece, raw_bins = _compute_ece_and_bins(y_te, p_raw, n_bins=30)
    platt_ece, platt_bins = _compute_ece_and_bins(y_te, p_platt, n_bins=30)
    iso_ece, iso_bins = _compute_ece_and_bins(y_te, p_iso, n_bins=30)

    raw_bins["series"] = "Raw Logistic Regression"
    platt_bins["series"] = "Platt Calibrated (fit on Train OOF)"
    iso_bins["series"] = "Isotonic Calibrated (fit on Train OOF)"
    cal_bins_all = pd.concat([raw_bins, platt_bins, iso_bins], ignore_index=True)
    cal_bins_all.to_csv(OUT_DIR / "calibration_bins.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Exact LinearSHAP values in log-odds space (matches shap.LinearExplainer)
    # ------------------------------------------------------------------
    scaler: StandardScaler = clf.named_steps["scale"]
    lr_model: LogisticRegression = clf.named_steps["lr"]
    Z_te = scaler.transform(X_te)
    # Training background mean in standardized space is 0.0 identically
    shap_matrix = Z_te * lr_model.coef_[0]
    shap_base = float(lr_model.intercept_[0])
    recon_logit = shap_base + shap_matrix.sum(axis=1)
    recon_prob = 1.0 / (1.0 + np.exp(-recon_logit))
    shap_additivity_err = float(np.max(np.abs(recon_prob - p_raw)))
    assert shap_additivity_err < 1e-12, f"SHAP additivity error: {shap_additivity_err}"

    # ------------------------------------------------------------------
    # 4. Retained-Customer Next-Quarter (90-day) Spend Model
    #    Trained strictly on March 2011 retained customers (churn == 0)
    #    Evaluated strictly on June 2011 retained customers (churn == 0)
    # ------------------------------------------------------------------
    b1s = _add_window_spend(b1, tx, TRAIN_CUTOFF)
    b2s = _add_window_spend(b2, tx, EVAL_CUTOFF)

    b1_ws_thr = float(b1s["total_qty"].quantile(0.99))
    b2_ws_thr = float(b2s["total_qty"].quantile(0.99))
    b1s["is_wholesale_num"] = (b1s["total_qty"] >= b1_ws_thr).astype(float)
    b2s["is_wholesale_num"] = (b2s["total_qty"] >= b2_ws_thr).astype(float)

    tr_ret = b1s[(b1s["churn"] == 0) & (b1s["future_90d_spend"] > 0)].copy()
    te_ret = b2s[(b2s["churn"] == 0) & (b2s["future_90d_spend"] > 0)].copy()

    def _prep_spend_X(df_in: pd.DataFrame) -> pd.DataFrame:
        mat = df_in[SPEND_FEATURES].copy()
        for c in ["recency", "frequency", "monetary", "total_qty", "avg_order", "last90_spend"]:
            mat[c] = np.log1p(mat[c].clip(lower=0))
        return mat.replace([np.inf, -np.inf], np.nan).fillna(0)

    Xs_tr = _prep_spend_X(tr_ret)
    ys_tr_log = np.log1p(tr_ret["future_90d_spend"].values)
    Xs_te_ret = _prep_spend_X(te_ret)
    ys_te_ret = te_ret["future_90d_spend"].values
    ys_te_ret_log = np.log1p(ys_te_ret)

    spend_pipe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=5.0))])
    oof_sp_log = cross_val_predict(
        spend_pipe, Xs_tr, ys_tr_log, cv=KFold(n_splits=5, shuffle=True, random_state=42)
    )
    resid_tr_log = ys_tr_log - oof_sp_log
    ws_tr_mask = tr_ret["is_wholesale_num"].values == 1.0

    # Segment-specific 90% empirical residual intervals from March 2011 OOF (5th–95th pct)
    q_ret_lo, q_ret_hi = np.quantile(resid_tr_log[~ws_tr_mask], [0.05, 0.95])
    q_ws_lo, q_ws_hi = np.quantile(resid_tr_log[ws_tr_mask], [0.05, 0.95])

    spend_pipe.fit(Xs_tr, ys_tr_log)

    # Evaluate strictly on June 2011 retained customers
    pred_te_ret_log = spend_pipe.predict(Xs_te_ret)
    ws_te_ret_mask = te_ret["is_wholesale_num"].values == 1.0
    lo_off_ret = np.where(ws_te_ret_mask, q_ws_lo, q_ret_lo)
    hi_off_ret = np.where(ws_te_ret_mask, q_ws_hi, q_ret_hi)
    pred_te_ret = np.expm1(pred_te_ret_log).clip(min=0.0)
    lo_te_ret = np.expm1(pred_te_ret_log + lo_off_ret).clip(min=0.0)
    hi_te_ret = np.expm1(pred_te_ret_log + hi_off_ret).clip(min=0.0)

    overall_cov = float(np.mean((ys_te_ret >= lo_te_ret) & (ys_te_ret <= hi_te_ret)))
    ws_cov = float(np.mean((ys_te_ret[ws_te_ret_mask] >= lo_te_ret[ws_te_ret_mask]) & (ys_te_ret[ws_te_ret_mask] <= hi_te_ret[ws_te_ret_mask])))
    ret_cov = float(np.mean((ys_te_ret[~ws_te_ret_mask] >= lo_te_ret[~ws_te_ret_mask]) & (ys_te_ret[~ws_te_ret_mask] <= hi_te_ret[~ws_te_ret_mask])))
    log_r2 = float(1.0 - np.sum((ys_te_ret_log - pred_te_ret_log) ** 2) / np.sum((ys_te_ret_log - ys_te_ret_log.mean()) ** 2))

    # Predict next-90d spend & 90% PI for ALL June 2011 evaluation customers (used conditionally if retained!)
    Xs_b2_all = _prep_spend_X(b2s)
    pred_b2_log = spend_pipe.predict(Xs_b2_all)
    ws_b2_mask = b2s["is_wholesale_num"].values == 1.0
    lo_off_all = np.where(ws_b2_mask, q_ws_lo, q_ret_lo)
    hi_off_all = np.where(ws_b2_mask, q_ws_hi, q_ret_hi)
    b2s["pred_next90_spend"] = np.expm1(pred_b2_log).clip(min=0.0)
    b2s["spend_pi_low"] = np.expm1(pred_b2_log + lo_off_all).clip(min=0.0)
    b2s["spend_pi_high"] = np.expm1(pred_b2_log + hi_off_all).clip(min=0.0)

    # Also compute wholesale Q1 2011 historical benchmark (Jan–Mar 2011) vs prediction interval
    q1_2011 = tx[(tx["invoicedate"] >= "2011-01-01") & (tx["invoicedate"] < "2011-04-01")]
    q1_spend = q1_2011.groupby("customer_id")["revenue"].sum()
    ws_b1_eval = b1s[b1s["is_wholesale_num"] == 1.0].copy()
    ws_b1_eval["q1_2011_actual_spend"] = ws_b1_eval["customer_id"].map(q1_spend).fillna(0.0)
    ws_b1_ret = tr_ret[tr_ret["is_wholesale_num"] == 1.0].copy()
    ws_b1_ret_oof_log = oof_sp_log[ws_tr_mask]
    ws_b1_ret_pred = np.expm1(ws_b1_ret_oof_log).clip(min=0.0)
    ws_b1_ret_lo = np.expm1(ws_b1_ret_oof_log + q_ws_lo).clip(min=0.0)
    ws_b1_ret_hi = np.expm1(ws_b1_ret_oof_log + q_ws_hi).clip(min=0.0)
    ws_q1_cov = float(
        np.mean(
            (ws_b1_ret["future_90d_spend"].values >= ws_b1_ret_lo)
            & (ws_b1_ret["future_90d_spend"].values <= ws_b1_ret_hi)
        )
    )

    # ------------------------------------------------------------------
    # 5. Build compact eval_customers.csv (4,338 rows — all UI needs!)
    # ------------------------------------------------------------------
    pre2 = tx[tx["invoicedate"] < EVAL_CUTOFF]
    country_mode = (
        pre2.groupby(["customer_id", "country"])["invoice"]
        .nunique()
        .reset_index(name="inv_cnt")
        .sort_values(["customer_id", "inv_cnt", "country"], ascending=[True, False, True])
        .drop_duplicates("customer_id")
        .set_index("customer_id")["country"]
    )

    eval_df = pred.merge(
        b2s[
            [
                "customer_id",
                "frequency",
                "total_qty",
                "avg_order",
                "first_order",
                "last90_spend",
                "future_90d_spend",
                "pred_next90_spend",
                "spend_pi_low",
                "spend_pi_high",
            ]
        ],
        on="customer_id",
        how="left",
    )
    eval_df["ml_probability_platt"] = p_platt
    eval_df["ml_probability_isotonic"] = p_iso
    eval_df["country"] = eval_df["customer_id"].map(country_mode).fillna("Unknown")
    eval_df["segment_geo"] = np.where(eval_df["country"] == "United Kingdom", "UK", "International")
    eval_df["segment_repeat"] = np.where(eval_df["frequency"] >= 2, "Repeat", "Single-purchase")
    eval_df["segment_channel"] = np.where(eval_df["total_qty"] >= b2_ws_thr, "Wholesale", "Retail")

    for j, feat in enumerate(MODEL_FEATURES):
        eval_df[f"shap_{feat}"] = shap_matrix[:, j]
    eval_df["shap_base_value"] = shap_base

    eval_df.to_csv(OUT_DIR / "eval_customers.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Segment-level Audit (exact 3 pairs, all sum to 4,338)
    # ------------------------------------------------------------------
    budget = max(1, int(len(eval_df) * DEFAULT_BUDGET_PCT))
    ev_vals = eval_df["ml_probability"] * DEFAULT_SAVE_RATE * DEFAULT_MARGIN * eval_df["last90_spend"] - DEFAULT_COST
    ev_target_ids = set(
        eval_df.assign(_ev=ev_vals)
        .sort_values("_ev", ascending=False)
        .query("_ev > 0")
        .head(budget)["customer_id"]
    )
    eval_df["_ev_targeted"] = eval_df["customer_id"].isin(ev_target_ids)

    seg_rows = []
    for dim_label, col_name in [
        ("Wholesale vs Retail", "segment_channel"),
        ("Single-purchase vs Repeat", "segment_repeat"),
        ("UK vs International", "segment_geo"),
    ]:
        for seg_val, grp in eval_df.groupby(col_name):
            n = len(grp)
            has_two_classes = grp["churn"].nunique() == 2 and n >= 2
            targ = grp[grp["_ev_targeted"]]
            n_targ = len(targ)
            exp_saves = float((targ["ml_probability"] * DEFAULT_SAVE_RATE).sum()) if n_targ else 0.0
            act_saves = float((targ["churn"] * DEFAULT_SAVE_RATE).sum()) if n_targ else 0.0
            seg_rows.append(
                {
                    "audit_dimension": dim_label,
                    "segment": seg_val,
                    "customers": n,
                    "churned": int(grp["churn"].sum()),
                    "churn_rate": float(grp["churn"].mean()),
                    "roc_auc": float(roc_auc_score(grp["churn"], grp["ml_probability"])) if has_two_classes else np.nan,
                    "pr_auc": float(average_precision_score(grp["churn"], grp["ml_probability"])) if has_two_classes else np.nan,
                    "brier_score": float(brier_score_loss(grp["churn"], grp["ml_probability"])),
                    "ev_targeted": n_targ,
                    "ev_expected_save_rate": (exp_saves / n_targ) if n_targ else np.nan,
                    "ev_simulated_save_rate": (act_saves / n_targ) if n_targ else np.nan,
                    "notes": "Small sample (interpret cautiously)" if n < 50 else "OK",
                }
            )
    seg_audit = pd.DataFrame(seg_rows)
    seg_audit.to_csv(OUT_DIR / "segment_audit.csv", index=False)

    # ------------------------------------------------------------------
    # 7. Temporal Drift Analysis (PSI & KS) + compact distribution bins
    # ------------------------------------------------------------------
    drift_rows = []
    dist_rows = []

    # 7a. Q4 2010 vs Rest of Year (Q1–Q3 2010) customer-level transaction distributions
    tx_2010 = tx[(tx["invoicedate"] >= "2010-01-01") & (tx["invoicedate"] < "2011-01-01")].copy()
    tx_2010["period"] = np.where(tx_2010["invoicedate"].dt.month.isin([10, 11, 12]), "Q4", "Q1-Q3")
    c2010 = tx_2010.groupby(["period", "customer_id"], as_index=False).agg(
        frequency=("invoice", "nunique"),
        monetary=("revenue", "sum"),
        total_qty=("quantity", "sum"),
    )
    c2010["avg_order"] = c2010["monetary"] / c2010["frequency"]
    q13 = c2010[c2010["period"] == "Q1-Q3"]
    q4 = c2010[c2010["period"] == "Q4"]

    for feat in ["frequency", "monetary", "total_qty", "avg_order"]:
        b_arr = q13[feat].values
        c_arr = q4[feat].values
        psi = _compute_psi(b_arr, c_arr)
        ks_res = ks_2samp(b_arr, c_arr)
        drift_rows.append(
            {
                "comparison": "Q4 2010 vs Q1–Q3 2010",
                "feature": feat,
                "baseline_n": len(b_arr),
                "current_n": len(c_arr),
                "baseline_median": float(np.median(b_arr)),
                "current_median": float(np.median(c_arr)),
                "psi": psi,
                "ks_stat": float(ks_res.statistic),
                "ks_pvalue": float(ks_res.pvalue),
                "psi_flag": "Major (>0.25)" if psi >= 0.25 else ("Moderate (0.10–0.25)" if psi >= 0.10 else "Stable (<0.10)"),
            }
        )
        dist_rows.extend(_build_hist_comparison(b_arr, c_arr, "Q4 2010 vs Q1–Q3 2010", feat, "Q1–Q3 2010", "Q4 2010"))

    # 7b. March 2011 vs June 2011 model feature snapshots
    for feat in MODEL_FEATURES:
        b_arr = b1[feat].values
        c_arr = b2[feat].values
        psi = _compute_psi(b_arr, c_arr)
        ks_res = ks_2samp(b_arr, c_arr)
        drift_rows.append(
            {
                "comparison": "June 2011 vs March 2011",
                "feature": feat,
                "baseline_n": len(b_arr),
                "current_n": len(c_arr),
                "baseline_median": float(np.median(b_arr)),
                "current_median": float(np.median(c_arr)),
                "psi": psi,
                "ks_stat": float(ks_res.statistic),
                "ks_pvalue": float(ks_res.pvalue),
                "psi_flag": "Major (>0.25)" if psi >= 0.25 else ("Moderate (0.10–0.25)" if psi >= 0.10 else "Stable (<0.10)"),
            }
        )
        dist_rows.extend(_build_hist_comparison(b_arr, c_arr, "June 2011 vs March 2011", feat, "March 2011", "June 2011"))

    pd.DataFrame(drift_rows).to_csv(OUT_DIR / "drift_report.csv", index=False)
    pd.DataFrame(dist_rows).to_csv(OUT_DIR / "drift_distributions.csv", index=False)

    # ------------------------------------------------------------------
    # 8. Wholesale Q1 next-quarter prediction intervals summary table
    # ------------------------------------------------------------------
    ws_test_df = eval_df[(eval_df["segment_channel"] == "Wholesale")].copy()
    ws_test_summary = {
        "n_wholesale_eval": int(len(ws_test_df)),
        "n_wholesale_retained_eval": int(ws_te_ret_mask.sum()),
        "n_wholesale_train_retained": int(ws_tr_mask.sum()),
        "wholesale_actual_mean_next90": float(ys_te_ret[ws_te_ret_mask].mean()),
        "wholesale_pred_mean_next90": float(pred_te_ret[ws_te_ret_mask].mean()),
        "wholesale_pi90_coverage_oot": ws_cov,
        "wholesale_q1_oof_coverage": ws_q1_cov,
        "wholesale_pi_log_low": float(q_ws_lo),
        "wholesale_pi_log_high": float(q_ws_hi),
        "wholesale_q1_2011_total_rev": float(q1_spend.reindex(ws_b1_eval["customer_id"]).fillna(0.0).sum()),
        "wholesale_q1_2011_median_rev": float(q1_spend.reindex(ws_b1_eval["customer_id"]).fillna(0.0).median()),
    }

    # ------------------------------------------------------------------
    # 9. Summary JSON (single source of truth for app startup)
    # ------------------------------------------------------------------
    dq_map = {str(r["metric"]): float(r["value"]) for _, r in dq.iterrows()}
    summary = {
        "dataset": {
            "original_rows": int(dq_map["Original rows"]),
            "clean_rows": int(dq_map["Final clean rows"]),
            "unique_customers": int(dq_map["Unique customers"]),
            "clean_revenue_gbp": float(dq_map["Clean revenue"]),
            "duplicates_removed": int(dq_map["Exact duplicate rows removed"]),
            "cancelled_removed": int(dq_map["Cancelled invoice rows removed"]),
            "missing_id_removed": int(dq_map["Missing customer ID rows removed"]),
            "invalid_removed": int(dq_map["Invalid quantity or price rows removed"]),
            "wholesale_flagged_full": int(dq_map["Wholesale customers flagged"]),
            "date_min": str(tx["invoicedate"].min().date()),
            "date_max": str(tx["invoicedate"].max().date()),
            "countries": int(tx["country"].nunique()),
        },
        "windows": {
            "train_cutoff": "2011-03-01",
            "train_window_end": "2011-05-30",
            "train_customers": int(len(b1)),
            "train_churn_rate": float(b1["churn"].mean()),
            "eval_cutoff": "2011-06-01",
            "eval_window_end": "2011-08-30",
            "eval_customers": int(len(b2)),
            "eval_churn_rate": float(b2["churn"].mean()),
            "overlap_customers": int(b1["customer_id"].isin(b2["customer_id"]).sum()),
            "lookback_days": 365,
            "prediction_days": 90,
        },
        "defaults": {
            "offer_cost_gbp": DEFAULT_COST,
            "save_rate": DEFAULT_SAVE_RATE,
            "margin": DEFAULT_MARGIN,
            "budget_pct": DEFAULT_BUDGET_PCT,
            "budget_gbp": float(budget * DEFAULT_COST),
            "budget_customers": int(budget),
        },
        "model_metrics_saved": metrics_saved.to_dict(orient="records"),
        "validation": {
            "in_time_cv": {
                "name": "In-time 5-fold CV (March 2011)",
                "roc_auc": float(roc_auc_score(y_tr, oof_raw)),
                "pr_auc": float(average_precision_score(y_tr, oof_raw)),
                "brier": float(brier_score_loss(y_tr, oof_raw)),
                "ece_30": intime_ece,
            },
            "out_of_time": {
                "name": "Out-of-time test (June 2011)",
                "roc_auc": float(roc_auc_score(y_te, p_raw)),
                "pr_auc": float(average_precision_score(y_te, p_raw)),
                "brier": float(brier_score_loss(y_te, p_raw)),
                "ece_30": raw_ece,
            },
            "baseline_oot": {
                "name": "Recency Baseline (June 2011)",
                "roc_auc": float(roc_auc_score(y_te, base_prob)),
                "pr_auc": float(average_precision_score(y_te, base_prob)),
                "brier": float(brier_score_loss(y_te, base_prob)),
                "ece_30": float(_compute_ece_and_bins(y_te, base_prob, n_bins=30)[0]),
            },
            "max_prob_diff_vs_predictions_csv": max_prob_diff,
            "shap_additivity_max_error": shap_additivity_err,
            "shap_base_value": shap_base,
            "lr_coefficients": dict(zip(MODEL_FEATURES, [float(x) for x in lr_model.coef_[0]])),
        },
        "calibration": {
            "n_bins": 30,
            "raw": {"ece_30": raw_ece, "brier": float(brier_score_loss(y_te, p_raw)), "roc_auc": float(roc_auc_score(y_te, p_raw)), "pr_auc": float(average_precision_score(y_te, p_raw))},
            "platt": {"ece_30": platt_ece, "brier": float(brier_score_loss(y_te, p_platt)), "roc_auc": float(roc_auc_score(y_te, p_platt)), "pr_auc": float(average_precision_score(y_te, p_platt))},
            "isotonic": {"ece_30": iso_ece, "brier": float(brier_score_loss(y_te, p_iso)), "roc_auc": float(roc_auc_score(y_te, p_iso)), "pr_auc": float(average_precision_score(y_te, p_iso))},
        },
        "spend_model": {
            "model_name": "Ridge Regression (alpha=5.0) on log1p-transformed pre-cutoff RFM + last90_spend + wholesale indicator",
            "target": "next-90-day revenue (£) for retained customers (churn == 0)",
            "train_n": int(len(tr_ret)),
            "test_n": int(len(te_ret)),
            "mae_gbp": float(mean_absolute_error(ys_te_ret, pred_te_ret)),
            "rmse_gbp": float(root_mean_squared_error(ys_te_ret, pred_te_ret)),
            "log_r2": log_r2,
            "overall_pi90_coverage": overall_cov,
            "retail_pi90_coverage": ret_cov,
            "retail_pi_log_low": float(q_ret_lo),
            "retail_pi_log_high": float(q_ret_hi),
            "wholesale": ws_test_summary,
        },
        "baseline_policy_results": ret_saved.to_dict(orient="records"),
    }

    (OUT_DIR / "dashboard_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Precompute complete.")
    print(f"  eval_customers.csv: {len(eval_df)} rows")
    print(f"  max_prob_diff vs predictions.csv: {max_prob_diff:.2e}")
    print(f"  SHAP additivity max error: {shap_additivity_err:.2e}")
    print(f"  30-bin ECE -> Raw: {raw_ece:.4f} | Platt: {platt_ece:.4f} | Isotonic: {iso_ece:.4f}")
    print(f"  Spend OOT Log-R2: {log_r2:.4f} | MAE: £{mean_absolute_error(ys_te_ret, pred_te_ret):,.2f} | PI90 cov: {overall_cov:.1%} (Retail {ret_cov:.1%}, Wholesale {ws_cov:.1%})")


if __name__ == "__main__":
    main()
