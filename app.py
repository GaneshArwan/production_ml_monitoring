"""Interactive Streamlit dashboard for production ML drift, data quality, and decay."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import altair as alt
import pandas as pd
from pydantic import ValidationError
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.guardrails import resolve_safe_path  # noqa: E402
from src.i18n import fmt_decimal, fmt_percent, t  # noqa: E402
from src.monitor import run_monitoring  # noqa: E402
from src.schemas import AlertThresholds, BatchMonitoringReport, MonitoringRunReport  # noqa: E402
from src.train import run_training  # noqa: E402

_SEVERITY_COLORS = {"OK": "#16a34a", "WARNING": "#d97706", "CRITICAL": "#dc2626"}
_DEFAULT_SLIDERS = {
    "psi_warning": 0.10,
    "psi_critical": 0.20,
    "auc_warning": 0.03,
    "auc_critical": 0.05,
}


@st.cache_data(show_spinner=False)
def _compute_cached_report(thresholds_payload: dict[str, float], locale: str) -> dict[str, Any]:
    thresholds = AlertThresholds(**thresholds_payload)
    model_file = resolve_safe_path(PROJECT_ROOT, Path("models/baseline_model.joblib"))
    if not model_file.is_file():
        run_training(project_root=PROJECT_ROOT)
    report = run_monitoring(
        project_root=PROJECT_ROOT,
        thresholds=thresholds,
        locale=locale,
        save_outputs=False,
    )
    return report.model_dump(mode="json")


def load_report(thresholds: AlertThresholds, locale: str) -> MonitoringRunReport:
    """Load matching precomputed report JSON or compute cached in-memory report."""
    report_path = resolve_safe_path(PROJECT_ROOT, Path("reports/monitoring_report.json"))
    if report_path.is_file():
        try:
            cached = MonitoringRunReport(**json.loads(report_path.read_text(encoding="utf-8")))
            if cached.thresholds == thresholds and cached.locale == locale:
                return cached
        except (OSError, json.JSONDecodeError, ValidationError):
            pass
    payload = _compute_cached_report(thresholds.model_dump(), locale)
    return MonitoringRunReport(**payload)


def build_feature_drift_table(batch: BatchMonitoringReport) -> pd.DataFrame:
    """Flatten numeric and categorical drift metrics into a uniform table."""
    rows = []
    for item in sorted(batch.feature_drift, key=lambda d: d.psi, reverse=True):
        p_val = item.ks_pvalue if item.feature_type == "numeric" else item.chi2_pvalue
        rows.append(
            {
                "Feature": item.feature,
                "Type": item.feature_type,
                "PSI": round(item.psi, 4),
                "Effect Size": round(item.effect_size, 4) if item.effect_size is not None else 0.0,
                "p-value": round(p_val, 4) if p_val is not None else 1.0,
                "Severity": item.severity,
            }
        )
    return pd.DataFrame(rows)


def _build_psi_chart(trend_df: pd.DataFrame, thresholds: AlertThresholds) -> alt.LayerChart:
    melted = trend_df.melt(
        id_vars=["batch_id"],
        value_vars=["max_psi", "prediction_psi"],
        var_name="Metric",
        value_name="PSI",
    )
    lines = (
        alt.Chart(melted)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("batch_id:N", title="Batch"),
            y=alt.Y("PSI:Q", title="PSI"),
            color=alt.Color("Metric:N", scale=alt.Scale(range=["#2563eb", "#0891b2"])),
            tooltip=["batch_id:N", "Metric:N", alt.Tooltip("PSI:Q", format=".3f")],
        )
    )
    warn_rule = (
        alt.Chart(pd.DataFrame({"y": [thresholds.psi_warning], "Limit": ["PSI Warning"]}))
        .mark_rule(strokeDash=[5, 4], color="#d97706", strokeWidth=1.5)
        .encode(y="y:Q", tooltip=["Limit:N", alt.Tooltip("y:Q", format=".2f")])
    )
    crit_rule = (
        alt.Chart(pd.DataFrame({"y": [thresholds.psi_critical], "Limit": ["PSI Critical"]}))
        .mark_rule(strokeDash=[5, 4], color="#dc2626", strokeWidth=1.5)
        .encode(y="y:Q", tooltip=["Limit:N", alt.Tooltip("y:Q", format=".2f")])
    )
    return (lines + warn_rule + crit_rule).properties(height=280)


def _build_perf_chart(
    trend_df: pd.DataFrame,
    baseline_auc: float,
    thresholds: AlertThresholds,
) -> alt.LayerChart:
    melted = trend_df.melt(
        id_vars=["batch_id"],
        value_vars=["auc_roc", "f1", "brier_score"],
        var_name="Metric",
        value_name="Value",
    )
    auc_floor = baseline_auc - thresholds.auc_drop_critical
    y_min = max(0.0, min(float(melted["Value"].min()), auc_floor) - 0.05)

    lines = (
        alt.Chart(melted)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("batch_id:N", title="Batch"),
            y=alt.Y("Value:Q", title="Score", scale=alt.Scale(domain=[y_min, 1.0])),
            color=alt.Color("Metric:N", scale=alt.Scale(range=["#16a34a", "#7c3aed", "#b45309"])),
            tooltip=["batch_id:N", "Metric:N", alt.Tooltip("Value:Q", format=".4f")],
        )
    )
    floor_rule = (
        alt.Chart(pd.DataFrame({"y": [auc_floor], "Limit": ["Critical AUC Floor"]}))
        .mark_rule(strokeDash=[5, 4], color="#dc2626", strokeWidth=1.5)
        .encode(y="y:Q", tooltip=["Limit:N", alt.Tooltip("y:Q", format=".4f")])
    )
    return (lines + floor_rule).properties(height=280)


def _build_feature_psi_bar(drift_df: pd.DataFrame, psi_critical: float) -> alt.LayerChart:
    bars = (
        alt.Chart(drift_df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("PSI:Q", title="PSI"),
            y=alt.Y("Feature:N", sort="-x", title=None),
            color=alt.Color(
                "Severity:N",
                scale=alt.Scale(
                    domain=list(_SEVERITY_COLORS.keys()),
                    range=list(_SEVERITY_COLORS.values()),
                ),
            ),
            tooltip=["Feature:N", "Type:N", alt.Tooltip("PSI:Q", format=".4f"), "Effect Size:Q", "p-value:Q", "Severity:N"],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"x": [psi_critical]}))
        .mark_rule(strokeDash=[5, 4], color="#dc2626", strokeWidth=1.5)
        .encode(x="x:Q")
    )
    return (bars + rule).properties(height=260)


def main() -> None:
    st.set_page_config(page_title="Production ML Monitoring", layout="wide")

    for key, val in _DEFAULT_SLIDERS.items():
        st.session_state.setdefault(key, val)

    locale = st.sidebar.selectbox("Language / Bahasa", options=["en", "id"], index=0)
    st.sidebar.header(t("sidebar_controls", locale))
    st.sidebar.caption(t("locale_label", locale))
    st.sidebar.subheader(t("threshold_header", locale))

    if st.sidebar.button(t("reset_defaults", locale)):
        for key, val in _DEFAULT_SLIDERS.items():
            st.session_state[key] = val

    psi_warning = st.sidebar.slider(
        t("psi_warn_label", locale), 0.05, 0.30, step=0.01, key="psi_warning"
    )
    if st.session_state["psi_critical"] < psi_warning:
        st.session_state["psi_critical"] = max(0.20, psi_warning)
    psi_critical = st.sidebar.slider(
        t("psi_crit_label", locale), max(psi_warning, 0.10), 0.50, step=0.01, key="psi_critical"
    )
    auc_warning = st.sidebar.slider(
        t("auc_warn_label", locale), 0.01, 0.10, step=0.005, key="auc_warning"
    )
    if st.session_state["auc_critical"] < auc_warning:
        st.session_state["auc_critical"] = max(0.05, auc_warning)
    auc_critical = st.sidebar.slider(
        t("auc_crit_label", locale), max(auc_warning, 0.02), 0.20, step=0.005, key="auc_critical"
    )

    thresholds = AlertThresholds(
        psi_warning=psi_warning,
        psi_critical=psi_critical,
        auc_drop_warning=auc_warning,
        auc_drop_critical=auc_critical,
    )

    report = load_report(thresholds, locale)

    st.title(t("dashboard_title", locale))
    st.caption(t("dashboard_subtitle", locale))

    latest = report.batches[-1]
    latest_status = t(f"severity_{latest.overall_severity.lower()}", locale)
    banner_msg = t(
        f"banner_{latest.overall_severity.lower()}",
        locale=locale,
        batch=latest.batch_id,
        status=latest_status,
        psi=fmt_decimal(latest.max_psi, locale),
        auc=fmt_decimal(latest.performance.auc_roc, locale),
        brier=fmt_decimal(latest.performance.brier_score, locale),
    )
    if latest.overall_severity == "CRITICAL":
        st.error(banner_msg)
    elif latest.overall_severity == "WARNING":
        st.warning(banner_msg)
    else:
        st.success(banner_msg)

    total_critical = sum(1 for b in report.batches for a in b.alerts if a.severity == "CRITICAL")
    brier_delta = latest.performance.brier_score - report.baseline_metrics.brier_score

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(t("kpi_batches", locale), str(len(report.batches)))
    col2.metric(t("kpi_baseline_auc", locale), fmt_decimal(report.baseline_metrics.auc_roc, locale))
    col3.metric(
        t("kpi_latest_auc", locale),
        fmt_decimal(latest.performance.auc_roc, locale),
        delta=fmt_decimal(-latest.auc_drop, locale),
    )
    col4.metric(
        t("kpi_latest_brier", locale),
        fmt_decimal(latest.performance.brier_score, locale),
        delta=fmt_decimal(brier_delta, locale),
        delta_color="inverse",
    )
    col5.metric(t("kpi_critical_alerts", locale), str(total_critical))

    trend_df = pd.DataFrame(
        [
            {
                "batch_id": b.batch_id,
                "status": t(f"severity_{b.overall_severity.lower()}", locale),
                "max_psi": b.max_psi,
                "prediction_psi": b.prediction_psi,
                "auc_roc": b.performance.auc_roc,
                "f1": b.performance.f1,
                "brier_score": b.performance.brier_score,
                "missing_rate": b.data_quality.missing_rate,
                "alerts": len(b.alerts),
            }
            for b in report.batches
        ]
    )

    tab_trends, tab_batch, tab_alerts = st.tabs(
        [t("tab_trends", locale), t("tab_batch", locale), t("tab_alerts", locale)]
    )

    with tab_trends:
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown(f"**{t('chart_psi', locale)}**")
            st.altair_chart(_build_psi_chart(trend_df, thresholds), width="stretch")
        with chart_col2:
            st.markdown(f"**{t('chart_auc', locale)}**")
            st.altair_chart(
                _build_perf_chart(trend_df, report.baseline_metrics.auc_roc, thresholds),
                width="stretch",
            )

        st.markdown(f"**{t('batch_summary_table', locale)}**")
        st.dataframe(trend_df, width="stretch", hide_index=True)

    batch_map = {b.batch_id: b for b in report.batches}
    with tab_batch:
        selected_id = st.selectbox(
            t("select_batch", locale),
            options=list(batch_map.keys()),
            index=len(batch_map) - 1,
        )
        selected = batch_map[selected_id]

        st.markdown(f"**{t('quality_section', locale)}**")
        q_cols = st.columns(6)
        q_cols[0].metric(t("metric_rows", locale), str(selected.data_quality.row_count))
        q_cols[1].metric(
            t("metric_missing_rate", locale),
            fmt_percent(selected.data_quality.missing_rate, locale),
        )
        q_cols[2].metric(
            t("metric_oor_rate", locale),
            fmt_percent(selected.data_quality.out_of_range_rate, locale),
        )
        q_cols[3].metric(
            t("metric_pred_psi", locale),
            fmt_decimal(selected.prediction_psi, locale),
        )
        q_cols[4].metric(
            t("metric_brier", locale),
            fmt_decimal(selected.performance.brier_score, locale),
        )
        q_cols[5].metric(
            t("metric_status", locale),
            t(f"severity_{selected.overall_severity.lower()}", locale),
        )

        drift_df = build_feature_drift_table(selected)
        st.markdown(f"**{t('chart_feature_psi', locale, batch=selected_id)}**")
        st.altair_chart(
            _build_feature_psi_bar(drift_df, thresholds.psi_critical),
            width="stretch",
        )

        st.markdown(f"**{t('feature_drift_table', locale)}**")
        st.dataframe(drift_df, width="stretch", hide_index=True)

    with tab_alerts:
        filter_col, _ = st.columns([1, 2])
        all_label = t("filter_all", locale)
        sev_filter = filter_col.selectbox(
            t("alert_filter_label", locale),
            options=[all_label, "CRITICAL", "WARNING"],
            index=0,
        )
        selected_alerts = selected.alerts
        if sev_filter != all_label:
            selected_alerts = [a for a in selected_alerts if a.severity == sev_filter]

        st.markdown(f"**{t('alerts_section', locale)} ({selected_id})**")
        if selected_alerts:
            alerts_df = pd.DataFrame([a.model_dump() for a in selected_alerts])
            st.dataframe(alerts_df, width="stretch", hide_index=True)
        else:
            st.info(t("no_alerts", locale))

        st.markdown(f"**{t('playbook_summary', locale)}**")
        st.info(t("playbook_body", locale))


if __name__ == "__main__":
    main()
