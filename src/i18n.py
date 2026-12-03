"""Internationalization and locale-aware number formatting via Babel."""

from __future__ import annotations

from babel.numbers import format_decimal, format_percent

SUPPORTED_LOCALES = ("en", "id")

_CATALOG: dict[str, dict[str, str]] = {
    "en": {
        "dashboard_title": "Production ML Monitoring Dashboard",
        "dashboard_subtitle": "Feature drift (PSI / KS / Chi-square), score stability, calibration, and classification decay across monthly batches.",
        "sidebar_controls": "Monitoring Controls",
        "locale_label": "Language / Bahasa",
        "threshold_header": "Alert Thresholds",
        "reset_defaults": "Reset to defaults",
        "psi_warn_label": "PSI Warning",
        "psi_crit_label": "PSI Critical",
        "auc_warn_label": "AUC Drop Warning",
        "auc_crit_label": "AUC Drop Critical",
        "banner_critical": "Action required on batch {batch}: status {status} | Max PSI {psi} | AUC {auc} | Brier {brier}. Quarantine pipeline defects and initiate retraining.",
        "banner_warning": "Watchlist on batch {batch}: status {status} | Max PSI {psi} | AUC {auc} | Brier {brier}. Inspect shifted features.",
        "banner_ok": "Healthy on batch {batch}: status {status} | Max PSI {psi} | AUC {auc} | Brier {brier}.",
        "kpi_batches": "Monitored Batches",
        "kpi_baseline_auc": "Baseline AUC-ROC",
        "kpi_latest_auc": "Latest Batch AUC-ROC",
        "kpi_latest_brier": "Latest Brier Score",
        "kpi_critical_alerts": "Total Critical Alerts",
        "tab_trends": "Trends & Trajectory",
        "tab_batch": "Batch Deep-Dive",
        "tab_alerts": "Alerts & Playbook",
        "chart_psi": "Are feature or prediction score distributions drifting beyond PSI limits?",
        "chart_auc": "Is discrimination (AUC-ROC / F1) or calibration (Brier) decaying over time?",
        "chart_feature_psi": "Feature PSI ranking for batch {batch}",
        "batch_summary_table": "Monthly Batch Summary",
        "batch_inspector": "Batch Diagnostics",
        "select_batch": "Select Batch",
        "quality_section": "Data Quality & Score Stability",
        "metric_rows": "Rows",
        "metric_missing_rate": "Missing Rate",
        "metric_oor_rate": "Out-of-Range Rate",
        "metric_pred_psi": "Prediction PSI",
        "metric_brier": "Brier Score",
        "metric_status": "Status",
        "feature_drift_table": "Feature-Level Statistical Diagnostics",
        "alerts_section": "Triggered Alerts",
        "alert_filter_label": "Filter by severity",
        "filter_all": "All",
        "no_alerts": "No alerts match the current filter and thresholds.",
        "playbook_summary": "Operational Response Guide",
        "playbook_body": "1. If missing rate >= 5% or out-of-range >= 3%, fix upstream ingestion before retraining.\n2. If AUC drop >= 0.05 persists with PSI >= 0.20, retrain on clean rolling windows and promote via shadow evaluation.\n3. Check Brier score alongside AUC to detect calibration drift before threshold tuning.",
        "severity_ok": "OK",
        "severity_warning": "WARNING",
        "severity_critical": "CRITICAL",
        "alert_psi": "Feature '{feature}' PSI={value} exceeds {severity} threshold ({threshold}).",
        "alert_ks": "Feature '{feature}' KS test p-value={value} below alpha ({threshold}).",
        "alert_chi2": "Feature '{feature}' Chi-square p-value={value} below alpha ({threshold}).",
        "alert_missing": "Batch missing rate {value} exceeds {severity} threshold ({threshold}).",
        "alert_oor": "Batch out-of-range rate {value} exceeds {severity} threshold ({threshold}).",
        "alert_auc_drop": "AUC-ROC dropped by {value} vs baseline ({threshold} limit).",
    },
    "id": {
        "dashboard_title": "Dasbor Pemantauan ML Produksi",
        "dashboard_subtitle": "Pergeseran fitur (PSI / KS / Chi-square), stabilitas skor, kalibrasi, dan penurunan klasifikasi per batch bulanan.",
        "sidebar_controls": "Kontrol Pemantauan",
        "locale_label": "Bahasa / Language",
        "threshold_header": "Ambang Batas Peringatan",
        "reset_defaults": "Kembalikan ke default",
        "psi_warn_label": "Peringatan PSI",
        "psi_crit_label": "Kritis PSI",
        "auc_warn_label": "Peringatan Penurunan AUC",
        "auc_crit_label": "Kritis Penurunan AUC",
        "banner_critical": "Tindakan diperlukan pada batch {batch}: status {status} | PSI Maks {psi} | AUC {auc} | Brier {brier}. Karantina anomali data dan jalankan retraining.",
        "banner_warning": "Pantauan pada batch {batch}: status {status} | PSI Maks {psi} | AUC {auc} | Brier {brier}. Periksa fitur yang bergeser.",
        "banner_ok": "Stabil pada batch {batch}: status {status} | PSI Maks {psi} | AUC {auc} | Brier {brier}.",
        "kpi_batches": "Batch Dipantau",
        "kpi_baseline_auc": "AUC-ROC Baseline",
        "kpi_latest_auc": "AUC-ROC Batch Terbaru",
        "kpi_latest_brier": "Brier Score Terbaru",
        "kpi_critical_alerts": "Total Peringatan Kritis",
        "tab_trends": "Tren & Trajektori",
        "tab_batch": "Bedah Batch",
        "tab_alerts": "Peringatan & Panduan",
        "chart_psi": "Apakah distribusi fitur atau skor prediksi melewati batas PSI?",
        "chart_auc": "Apakah diskriminasi (AUC-ROC / F1) atau kalibrasi (Brier) menurun?",
        "chart_feature_psi": "Peringkat PSI fitur untuk batch {batch}",
        "batch_summary_table": "Ringkasan Batch Bulanan",
        "batch_inspector": "Diagnostik Batch",
        "select_batch": "Pilih Batch",
        "quality_section": "Kualitas Data & Stabilitas Skor",
        "metric_rows": "Jumlah Baris",
        "metric_missing_rate": "Rasio Data Hilang",
        "metric_oor_rate": "Rasio di Luar Rentang",
        "metric_pred_psi": "PSI Skor Prediksi",
        "metric_brier": "Skor Brier",
        "metric_status": "Status",
        "feature_drift_table": "Diagnostik Statistik Tingkat Fitur",
        "alerts_section": "Peringatan Aktif",
        "alert_filter_label": "Filter tingkat keparahan",
        "filter_all": "Semua",
        "no_alerts": "Tidak ada peringatan sesuai filter dan ambang batas saat ini.",
        "playbook_summary": "Panduan Respons Operasional",
        "playbook_body": "1. Jika data hilang >= 5% atau di luar rentang >= 3%, perbaiki pipeline hulu sebelum retraining.\n2. Jika penurunan AUC >= 0.05 disertai PSI >= 0.20, latih ulang pada jendela data bersih dan uji shadow.\n3. Pantau Brier score bersama AUC untuk mendeteksi pergeseran kalibrasi.",
        "severity_ok": "AMAN",
        "severity_warning": "PERINGATAN",
        "severity_critical": "KRITIS",
        "alert_psi": "PSI fitur '{feature}'={value} melampaui ambang {severity} ({threshold}).",
        "alert_ks": "Nilai-p uji KS fitur '{feature}'={value} di bawah alfa ({threshold}).",
        "alert_chi2": "Nilai-p Chi-square fitur '{feature}'={value} di bawah alfa ({threshold}).",
        "alert_missing": "Rasio data hilang {value} melampaui ambang {severity} ({threshold}).",
        "alert_oor": "Rasio nilai di luar rentang {value} melampaui ambang {severity} ({threshold}).",
        "alert_auc_drop": "AUC-ROC turun sebesar {value} dari baseline (batas {threshold}).",
    },
}


def normalize_locale(locale: str | None) -> str:
    """Return a supported locale code, falling back to 'en'."""
    if not locale or not locale.strip():
        return "en"
    short = locale.strip().split("-")[0].split("_")[0].lower()
    return short if short in SUPPORTED_LOCALES else "en"


def t(key: str, locale: str = "en", **kwargs: object) -> str:
    """Translate a catalog key into the requested locale and format placeholders."""
    loc = normalize_locale(locale)
    template = _CATALOG[loc].get(key) or _CATALOG["en"].get(key, key)
    return template.format(**kwargs) if kwargs else template


def fmt_decimal(value: float, locale: str = "en", digits: int = 3) -> str:
    """Format a floating-point number using Babel locale rules."""
    loc = normalize_locale(locale)
    pattern = f"#,##0.{'0' * digits}" if digits > 0 else "#,##0"
    return format_decimal(value, format=pattern, locale=loc)


def fmt_percent(value: float, locale: str = "en", digits: int = 1) -> str:
    """Format a ratio in [0, 1] as a localized percentage string."""
    loc = normalize_locale(locale)
    pattern = f"#,##0.{'0' * digits}%" if digits > 0 else "#,##0%"
    return format_percent(value, format=pattern, locale=loc)
