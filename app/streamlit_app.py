"""Main Streamlit dashboard application for CSE SL20 Analytics."""

from __future__ import annotations

import html
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.charts import (  # noqa: E402
    build_all_stocks_comparison_chart,
    build_confusion_matrix_chart,
    build_direction_prob_chart,
    build_feature_importance_chart,
    build_market_trend_area_chart,
    build_price_chart,
    build_risk_ranking_chart,
)
from app.predictor import (  # noqa: E402
    MODELS_DIR,
    get_all_latest_forecasts,
    get_latest_forecast,
    get_stock_catalog,
    has_benchmark_index_csv,
    load_all_stocks_summary,
    load_audit_table,
    load_cleaning_breaks,
    load_price_history,
    load_processed_dataset,
    load_protocol,
    train_or_load_models,
)

st.set_page_config(
    page_title="CSE SL20 Analytics — ML Forecast & Risk",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS: list[tuple[str, str, str]] = [
    ("Market Overview", "Market Overview", ":material/grid_view:"),
    ("Individual Stock Analysis", "Individual Stock Analysis", ":material/trending_up:"),
    ("AI Predictions", "AI Predictions", ":material/auto_awesome:"),
    ("Risk Analysis", "Risk Analysis", ":material/shield:"),
    ("Model Performance", "Model Performance", ":material/bar_chart:"),
    ("Data Explorer", "Data Explorer", ":material/storage:"),
    ("Settings", "Settings", ":material/settings:"),
]


# ---------------------------------------------------------------------------
# Styling (Figma Dark Financial Terminal Theme)
# ---------------------------------------------------------------------------
def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
            --bg-canvas: #0b0f17;
            --bg-sidebar: #0e141f;
            --bg-card: #131a27;
            --bg-well: #0d131e;
            --border-subtle: #1e293b;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --accent-teal: #14b8a6;
            --accent-teal-bright: #2dd4bf;
            --accent-emerald: #10b981;
            --accent-red: #f87171;
            --accent-amber: #fbbf24;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        [data-testid="stStatusWidget"],
        [data-testid="stAppDeployButton"],
        [data-testid="stDecoration"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent;
            height: 2.25rem;
        }

        .stApp {
            background-color: var(--bg-canvas);
            color: var(--text-primary);
        }

        .main .block-container {
            padding-top: 1.35rem;
            padding-bottom: 2.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1440px;
        }

        /* Sidebar container & layout */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-sidebar) !important;
            border-right: 1px solid var(--border-subtle) !important;
        }
        section[data-testid="stSidebar"][aria-expanded="true"] {
            width: 248px !important;
            min-width: 248px !important;
            max-width: 248px !important;
        }
        section[data-testid="stSidebar"] > div:first-child,
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            background-color: var(--bg-sidebar) !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
            padding: 0.55rem 0.75rem 0.1rem 0.75rem !important;
            min-height: 0 !important;
            height: auto !important;
            margin-bottom: 0 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding: 0.25rem 0.75rem 1rem 0.75rem !important;
        }
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.22rem !important;
        }

        /* Sidebar brand header */
        .cse-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 2px 4px 12px 4px;
            margin-bottom: 6px;
            border-bottom: 1px solid var(--border-subtle);
        }
        .cse-brand-icon {
            width: 32px;
            height: 32px;
            border-radius: 8px;
            background: rgba(20, 184, 166, 0.14);
            border: 1px solid rgba(45, 212, 191, 0.35);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #2dd4bf;
            flex-shrink: 0;
        }
        .cse-brand-title {
            font-size: 13.5px;
            font-weight: 700;
            color: #f1f5f9;
            line-height: 1.2;
        }
        .cse-brand-sub {
            font-size: 11px;
            color: #64748b;
            line-height: 1.2;
            margin-top: 2px;
        }

        /* Sidebar navigation buttons */
        section[data-testid="stSidebar"] div[data-testid="stButton"] {
            margin: 0 !important;
            width: 100% !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] button {
            width: 100% !important;
            min-height: 36px !important;
            height: auto !important;
            display: flex !important;
            align-items: center !important;
            justify-content: flex-start !important;
            text-align: left !important;
            gap: 8px !important;
            background: transparent !important;
            border: 1px solid transparent !important;
            color: #94a3b8 !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            padding: 0.45rem 0.65rem !important;
            border-radius: 8px !important;
            transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease !important;
            box-shadow: none !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] button > div,
        section[data-testid="stSidebar"] div[data-testid="stButton"] button [data-testid="stMarkdownContainer"],
        section[data-testid="stSidebar"] div[data-testid="stButton"] button p {
            width: 100% !important;
            text-align: left !important;
            justify-content: flex-start !important;
            margin: 0 !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            font-size: 13px !important;
            line-height: 1.25 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] button [data-testid="stIconMaterial"] {
            font-size: 17px !important;
            color: inherit !important;
            flex-shrink: 0 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover {
            background: rgba(30, 41, 59, 0.55) !important;
            color: #f1f5f9 !important;
            border-color: transparent !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] button[data-testid="stBaseButton-primary"],
        section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] {
            background: rgba(20, 184, 166, 0.14) !important;
            border: 1px solid rgba(45, 212, 191, 0.35) !important;
            color: #2dd4bf !important;
            font-weight: 600 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover,
        section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"]:hover {
            background: rgba(20, 184, 166, 0.22) !important;
            color: #5eead4 !important;
        }

        /* Bottom sidebar status card */
        .cse-pipeline-card {
            margin-top: 2.25rem;
            background: #131a27;
            border: 1px solid #1e293b;
            border-radius: 10px;
            padding: 12px 13px;
            font-size: 11.5px;
            color: #94a3b8;
            line-height: 1.55;
        }
        .cse-pipeline-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 8px;
            margin-bottom: 8px;
            border-bottom: 1px solid #1e293b;
        }
        .cse-pipeline-label {
            color: #94a3b8;
            font-weight: 500;
        }
        .cse-pipeline-ready {
            color: #10b981;
            font-weight: 600;
            display: inline-flex;
            align-items: center;
            gap: 5px;
            font-size: 11px;
        }
        .cse-dot-green {
            width: 6px;
            height: 6px;
            border-radius: 999px;
            background: #10b981;
            display: inline-block;
        }
        .cse-dot-amber {
            width: 7px;
            height: 7px;
            border-radius: 999px;
            background: #f59e0b;
            display: inline-block;
        }
        .cse-pipeline-meta {
            color: #94a3b8;
            font-size: 11px;
        }
        .cse-pipeline-meta strong {
            color: #e2e8f0;
            font-weight: 600;
        }

        /* Page Header */
        .cse-page-header {
            display: flex;
            flex-wrap: wrap;
            align-items: flex-start;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 18px;
        }
        .cse-page-title-row {
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }
        .cse-page-title {
            font-size: 26px;
            font-weight: 700;
            color: #f8fafc;
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.2;
        }
        .cse-page-subtitle {
            font-size: 13px;
            color: #94a3b8;
            margin-top: 5px;
            margin-bottom: 0;
        }
        .cse-badge-pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 3px 9px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.3);
            color: #34d399;
        }
        .cse-badge-muted {
            background: rgba(148, 163, 184, 0.12);
            border: 1px solid rgba(148, 163, 184, 0.25);
            color: #94a3b8;
        }
        .cse-sync-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: #131a27;
            border: 1px solid #1e293b;
            border-radius: 8px;
            padding: 7px 12px;
            font-size: 12px;
            color: #cbd5e1;
            font-family: 'JetBrains Mono', monospace;
            white-space: nowrap;
        }
        .cse-sync-sep {
            color: #334155;
        }

        /* KPI Cards */
        .cse-kpi-card {
            background: #131a27;
            border: 1px solid #1e293b;
            border-radius: 12px;
            padding: 16px 18px;
            height: 100%;
            min-height: 118px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .cse-kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 10px;
        }
        .cse-kpi-label {
            font-size: 12px;
            font-weight: 500;
            color: #94a3b8;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .cse-kpi-icon {
            font-size: 15px;
            opacity: 0.9;
        }
        .cse-kpi-value-row {
            display: flex;
            align-items: baseline;
            gap: 8px;
            flex-wrap: wrap;
        }
        .cse-kpi-value {
            font-size: 26px;
            font-weight: 700;
            color: #f8fafc;
            font-family: 'JetBrains Mono', monospace;
            letter-spacing: -0.02em;
            line-height: 1.15;
        }
        .cse-kpi-delta-pos {
            font-size: 13px;
            font-weight: 600;
            color: #10b981;
            font-family: 'JetBrains Mono', monospace;
        }
        .cse-kpi-delta-neg {
            font-size: 13px;
            font-weight: 600;
            color: #f87171;
            font-family: 'JetBrains Mono', monospace;
        }
        .cse-kpi-sub {
            font-size: 11.5px;
            color: #64748b;
            margin-top: 8px;
        }

        /* Badges */
        .cse-tier-low {
            background: rgba(16, 185, 129, 0.14);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.35);
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 11px;
            font-weight: 600;
        }
        .cse-tier-medium {
            background: rgba(245, 158, 11, 0.16);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.35);
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 11px;
            font-weight: 600;
        }
        .cse-tier-high {
            background: rgba(239, 68, 68, 0.16);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.35);
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 11px;
            font-weight: 600;
        }
        .cse-dir-up {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            background: rgba(16, 185, 129, 0.15);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.32);
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .cse-dir-notup {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            background: rgba(239, 68, 68, 0.15);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.32);
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.02em;
        }

        /* Panels & Series Bar */
        .cse-panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 4px;
        }
        .cse-panel-title {
            font-size: 16px;
            font-weight: 600;
            color: #f8fafc;
            display: inline-flex;
            align-items: center;
            gap: 9px;
        }
        .cse-panel-sub {
            font-size: 12px;
            color: #64748b;
            margin-bottom: 12px;
        }
        .cse-series-bar {
            background: #0d131e;
            border: 1px solid #1e293b;
            border-radius: 8px;
            padding: 9px 14px;
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 20px;
            font-size: 12px;
            color: #94a3b8;
            margin-top: 6px;
            margin-bottom: 8px;
        }
        .cse-series-bar .mono {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 600;
            color: #f1f5f9;
        }
        .cse-series-bar .teal {
            color: #2dd4bf;
            font-weight: 600;
        }
        .cse-series-bar .pos {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 600;
            color: #10b981;
        }
        .cse-series-bar .neg {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 600;
            color: #f87171;
        }

        /* Signals Table */
        .cse-table-wrap {
            width: 100%;
            overflow-x: auto;
            border: 1px solid #1e293b;
            border-radius: 10px;
            background: #101723;
        }
        table.cse-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }
        table.cse-table thead th {
            text-align: left;
            padding: 11px 14px;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #64748b;
            background: #0d131e;
            border-bottom: 1px solid #1e293b;
            white-space: nowrap;
        }
        table.cse-table thead th.num,
        table.cse-table tbody td.num {
            text-align: right;
            font-family: 'JetBrains Mono', monospace;
        }
        table.cse-table tbody td {
            padding: 11px 14px;
            border-bottom: 1px solid #182234;
            color: #e2e8f0;
            vertical-align: middle;
        }
        table.cse-table tbody tr:last-child td {
            border-bottom: none;
        }
        table.cse-table tbody tr:hover {
            background: rgba(30, 41, 59, 0.35);
        }
        .cse-sym {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            color: #2dd4bf;
            font-size: 12.5px;
        }

        /* Bottom Market Insight Cards */
        .cse-insight-card {
            background: #131a27;
            border: 1px solid #1e293b;
            border-radius: 12px;
            padding: 15px 16px;
            height: 100%;
            min-height: 122px;
        }
        .cse-insight-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.05em;
            color: #94a3b8;
            text-transform: uppercase;
            margin-bottom: 10px;
        }
        .cse-insight-main {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            margin-bottom: 8px;
        }
        .cse-insight-ticker {
            font-size: 20px;
            font-weight: 700;
            color: #f8fafc;
            font-family: 'JetBrains Mono', monospace;
        }
        .cse-insight-desc {
            font-size: 12px;
            color: #94a3b8;
            line-height: 1.45;
        }

        /* Main-Area Widget Overrides */
        div[data-testid="stSelectbox"] label,
        div[data-testid="stRadio"] label,
        div[data-testid="stMultiSelect"] label,
        div[data-testid="stTextInput"] label {
            color: #94a3b8 !important;
            font-size: 12px !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #0d131e !important;
            border-color: #263246 !important;
            color: #f1f5f9 !important;
            border-radius: 8px !important;
        }
        section[data-testid="stMain"] div[data-testid="stDownloadButton"] > button,
        section[data-testid="stMain"] div.stButton > button {
            background-color: #161f30;
            border: 1px solid #2b3950;
            color: #e2e8f0;
            border-radius: 8px;
            font-size: 12.5px;
            font-weight: 500;
            padding: 0.42rem 0.85rem;
        }
        section[data-testid="stMain"] div[data-testid="stDownloadButton"] > button:hover,
        section[data-testid="stMain"] div.stButton > button:hover {
            border-color: #14b8a6;
            color: #2dd4bf;
            background-color: #182436;
        }
        section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-primary"],
        section[data-testid="stMain"] div.stButton > button[kind="primary"] {
            background-color: #0f766e;
            border-color: #14b8a6;
            color: #f8fafc;
            font-weight: 600;
        }
        section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-primary"]:hover,
        section[data-testid="stMain"] div.stButton > button[kind="primary"]:hover {
            background-color: #0d9488;
            color: #ffffff;
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid #1e293b;
            border-radius: 10px;
            overflow: hidden;
        }

        .cse-section-heading {
            font-size: 15px;
            font-weight: 600;
            color: #f1f5f9;
            margin: 18px 0 10px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_html(raw_html: str) -> None:
    """Render HTML without leading indentation or blank lines so Markdown never treats it as a code block."""
    compact = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def _render_client_csv_export_button(
    label: str,
    columns: list[str],
    rows: list[list[Any]],
    filename: str,
) -> None:
    """Render a button that generates and downloads a UTF-8 BOM CSV strictly client-side via Blob."""
    payload_json = json.dumps({"columns": columns, "rows": rows, "filename": filename}).replace("</", "<\\/")
    safe_label = html.escape(label)
    component_html = f"""
    <!doctype html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      html, body {{
        margin: 0;
        padding: 0;
        background: transparent;
        overflow: hidden;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      }}
      .cse-export-btn {{
        width: 100%;
        height: 38px;
        box-sizing: border-box;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 7px;
        background-color: #161f30;
        border: 1px solid #2b3950;
        color: #e2e8f0;
        border-radius: 8px;
        font-size: 12.5px;
        font-weight: 500;
        font-family: inherit;
        padding: 0 12px;
        cursor: pointer;
        transition: border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease;
        white-space: nowrap;
      }}
      .cse-export-btn:hover {{
        border-color: #14b8a6;
        color: #2dd4bf;
        background-color: #182436;
      }}
      .cse-export-btn:active {{
        transform: translateY(0.5px);
      }}
      .cse-export-btn svg {{
        width: 14px;
        height: 14px;
        flex-shrink: 0;
      }}
    </style>
    </head>
    <body>
      <button type="button" class="cse-export-btn" id="csvExportBtn">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
          <polyline points="7 10 12 15 17 10"/>
          <line x1="12" y1="15" x2="12" y2="3"/>
        </svg>
        <span id="csvExportText">{safe_label}</span>
      </button>
      <script>
        (function () {{
          const payload = {payload_json};
          function escapeCsvCell(value) {{
            if (value === null || value === undefined) {{
              return "";
            }}
            const str = String(value);
            if (/[",\\r\\n]/.test(str)) {{
              return '"' + str.replace(/"/g, '""') + '"';
            }}
            return str;
          }}
          function buildCsv(columns, rows) {{
            const lines = [];
            lines.push(columns.map(escapeCsvCell).join(","));
            for (let i = 0; i < rows.length; i++) {{
              lines.push(rows[i].map(escapeCsvCell).join(","));
            }}
            return lines.join("\\r\\n");
          }}
          const btn = document.getElementById("csvExportBtn");
          const txt = document.getElementById("csvExportText");
          btn.addEventListener("click", function () {{
            const csvContent = "\\uFEFF" + buildCsv(payload.columns, payload.rows);
            const blob = new Blob([csvContent], {{ type: "text/csv;charset=utf-8;" }});
            const url = URL.createObjectURL(blob);
            const link = document.createElement("a");
            link.href = url;
            link.setAttribute("download", payload.filename);
            link.style.display = "none";
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
            window.setTimeout(function () {{
              URL.revokeObjectURL(url);
            }}, 1000);
            if (txt) {{
              const orig = txt.textContent;
              txt.textContent = "Downloaded CSV";
              window.setTimeout(function () {{
                txt.textContent = orig;
              }}, 1600);
            }}
          }});
        }})();
      </script>
    </body>
    </html>
    """
    st.iframe(component_html, width="stretch", height=40)


# ---------------------------------------------------------------------------
# Reusable UI Builders
# ---------------------------------------------------------------------------
def _render_page_header(
    title: str,
    subtitle: str,
    sync_date: str,
    badge_text: str = "Live ML Models",
    badge_muted: bool = False,
) -> None:
    badge_cls = "cse-badge-pill cse-badge-muted" if badge_muted else "cse-badge-pill"
    _render_html(
        f"""
        <div class="cse-page-header">
            <div>
                <div class="cse-page-title-row">
                    <h1 class="cse-page-title">{html.escape(title)}</h1>
                    <span class="{badge_cls}">{html.escape(badge_text)}</span>
                </div>
                <p class="cse-page-subtitle">{html.escape(subtitle)}</p>
            </div>
            <div class="cse-sync-pill">
                <span class="cse-dot-amber"></span>
                <span>CSE: Closed</span>
                <span class="cse-sync-sep">|</span>
                <span>Sync: {html.escape(sync_date)}</span>
            </div>
        </div>
        """
    )


def _render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    icon_html: str = "",
    delta_html: str = "",
    badge_html: str = "",
) -> None:
    sub_html = f'<div class="cse-kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    _render_html(
        f"""
        <div class="cse-kpi-card">
            <div class="cse-kpi-top">
                <span class="cse-kpi-label">{html.escape(label)} {badge_html}</span>
                <span class="cse-kpi-icon">{icon_html}</span>
            </div>
            <div class="cse-kpi-value-row">
                <span class="cse-kpi-value">{html.escape(value)}</span>
                {delta_html}
            </div>
            {sub_html}
        </div>
        """
    )


def _risk_tier_badge_html(risk_level: str) -> str:
    lvl = risk_level.strip().lower()
    cls = "cse-tier-low" if lvl == "low" else ("cse-tier-medium" if lvl == "medium" else "cse-tier-high")
    return f'<span class="{cls}">{html.escape(risk_level)}</span>'


def _direction_badge_html(direction_label: str) -> str:
    if direction_label == "UP":
        return '<span class="cse-dir-up">&#8599; UP</span>'
    return '<span class="cse-dir-notup">&#8600; NOT-UP</span>'


def _render_signals_table(forecasts: list[dict[str, Any]]) -> None:
    rows_html: list[str] = []
    for fc in forecasts:
        chg = float(fc["daily_change_pct"])
        chg_color = "#10b981" if chg >= 0 else "#f87171"
        risk_val = float(fc["predicted_risk_range"])
        lvl = fc["risk_level"].lower()
        risk_color = "#f87171" if lvl == "high" else ("#fbbf24" if lvl == "medium" else "#e2e8f0")
        conf_str = f"{float(fc['confidence_score']) * 100.0:.1f}%"

        rows_html.append(
            "<tr>"
            f'<td><span class="cse-sym">{html.escape(fc["symbol"])}</span></td>'
            f'<td>{html.escape(fc["name"])}</td>'
            f'<td class="num">{float(fc["latest_close_lkr"]):,.2f}</td>'
            f'<td class="num" style="color:{chg_color};font-weight:600;">{chg:+.2f}%</td>'
            f'<td>{_direction_badge_html(fc["direction_label"])}</td>'
            f'<td class="num" style="color:{risk_color};font-weight:600;">{risk_val:.4f}</td>'
            f'<td class="num" style="color:#cbd5e1;">{conf_str}</td>'
            "</tr>"
        )

    table_html = (
        '<div class="cse-table-wrap">'
        '<table class="cse-table">'
        "<thead><tr>"
        "<th>SYMBOL</th>"
        "<th>COMPANY NAME</th>"
        '<th class="num">CLOSE (LKR)</th>'
        '<th class="num">DAILY CHANGE</th>'
        "<th>PREDICTED DIRECTION</th>"
        '<th class="num">PREDICTED RISK</th>'
        '<th class="num">CONFIDENCE</th>'
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        "</div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _render_insight_card(
    title: str,
    icon_html: str,
    headline_left: str,
    headline_right_html: str,
    description: str,
    foot_note: str = "",
) -> None:
    foot_html = (
        f'<div style="font-size:11px;color:#64748b;margin-top:8px;">{html.escape(foot_note)}</div>'
        if foot_note
        else ""
    )
    main_block = (
        f'<div class="cse-insight-main">'
        f'<span class="cse-insight-ticker">{html.escape(headline_left)}</span>'
        f"{headline_right_html}"
        f"</div>"
        if headline_left
        else ""
    )
    _render_html(
        f"""
        <div class="cse-insight-card">
            <div class="cse-insight-head">
                <span>{html.escape(title)}</span>
                <span>{icon_html}</span>
            </div>
            {main_block}
            <div class="cse-insight-desc">{description}</div>
            {foot_html}
        </div>
        """
    )


def _filter_by_window(df: pd.DataFrame, window: str) -> pd.DataFrame:
    if df.empty or window == "ALL":
        return df
    days_map = {"1M": 30, "3M": 90, "6M": 182, "1Y": 365, "3Y": 1095}
    cutoff = df["Date"].max() - pd.Timedelta(days=days_map.get(window, 182))
    out = df.loc[df["Date"] >= cutoff]
    return out if not out.empty else df


def _format_p(p: float) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "N/A"
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


# ---------------------------------------------------------------------------
# Cached Data Accessors
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_all_forecasts() -> list[dict[str, Any]]:
    return get_all_latest_forecasts()


@st.cache_data(show_spinner=False)
def cached_all_summary() -> pd.DataFrame:
    return load_all_stocks_summary()


@st.cache_data(show_spinner=False)
def cached_price_history(symbol: str) -> pd.DataFrame:
    return load_price_history(symbol)


# ---------------------------------------------------------------------------
# Page Views
# ---------------------------------------------------------------------------
def _on_mo_jump_change() -> None:
    val = st.session_state.get("mo_jump", "All 11 SL20 Stocks")
    if val != "All 11 SL20 Stocks":
        sym = val.split(" — ")[0].strip()
        st.session_state["selected_symbol"] = sym
        st.session_state["mo_chart_series"] = val


def _on_mo_chart_series_change() -> None:
    val = st.session_state.get("mo_chart_series", "")
    if " — " in val:
        sym = val.split(" — ")[0].strip()
        st.session_state["selected_symbol"] = sym
        if st.session_state.get("mo_jump", "All 11 SL20 Stocks") != "All 11 SL20 Stocks":
            st.session_state["mo_jump"] = val


def _render_market_overview(forecasts: list[dict[str, Any]], sync_date: str) -> None:
    _render_page_header(
        title="Market Overview",
        badge_text="Live ML Models",
        subtitle="Colombo Stock Exchange S&P SL20 historical trends, next-day ML direction signals, and intraday risk estimates.",
        sync_date=sync_date,
    )

    jump_options = ["All 11 SL20 Stocks"] + [f"{f['symbol']} — {f['name']}" for f in forecasts]
    if "mo_jump" not in st.session_state or st.session_state["mo_jump"] not in jump_options:
        st.session_state["mo_jump"] = "All 11 SL20 Stocks"

    active_jump = st.session_state["mo_jump"]
    is_single_stock = active_jump != "All 11 SL20 Stocks"
    focus_sym = active_jump.split(" — ")[0].strip() if is_single_stock else None
    focus_fc = next((f for f in forecasts if f["symbol"] == focus_sym), None) if focus_sym else None

    ctrl_left, ctrl_right = st.columns([4.5, 1.5])
    with ctrl_left:
        if focus_fc is not None:
            st.caption(
                f"Universe: {focus_fc['symbol']} — {focus_fc['name']} (1 of {len(forecasts)} SL20 Stocks)  •  "
                f"Latest trading close: {focus_fc['latest_date']}"
            )
        else:
            st.caption(f"Universe: All {len(forecasts)} S&P SL20 Research Stocks  •  Latest trading close: {sync_date}")
    with ctrl_right:
        st.selectbox(
            "Universe Filter",
            options=jump_options,
            label_visibility="collapsed",
            key="mo_jump",
            on_change=_on_mo_jump_change,
        )

    n_stocks = len(forecasts)
    n_up = sum(1 for f in forecasts if f["direction_label"] == "UP")
    up_pct = (n_up / n_stocks * 100.0) if n_stocks else 0.0
    avg_risk = sum(float(f["predicted_risk_range"]) for f in forecasts) / n_stocks if n_stocks else 0.0
    q33 = float(pd.Series([f["risk_quantiles"]["q33"] for f in forecasts]).mean())
    q67 = float(pd.Series([f["risk_quantiles"]["q67"] for f in forecasts]).mean())
    avg_risk_tier = "Low" if avg_risk < q33 else ("Medium" if avg_risk < q67 else "High")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if focus_fc is not None:
            _render_kpi_card(
                label="Tracked Stocks",
                value=f"1 / {n_stocks}",
                subtext=f"Focused: {focus_fc['symbol']} — {focus_fc['name']}",
                icon_html='<span style="color:#2dd4bf;">&#9641;</span>',
            )
        else:
            _render_kpi_card(
                label="Tracked Stocks",
                value=str(n_stocks),
                subtext="CSE S&P SL20 Constituents",
                icon_html='<span style="color:#2dd4bf;">&#9641;</span>',
            )
    with c2:
        if has_benchmark_index_csv():
            _render_kpi_card(
                label="S&P SL20 Index",
                value="Loaded",
                subtext="Benchmark index CSV active",
                icon_html='<span style="color:#10b981;">&#8599;</span>',
            )
        else:
            _render_kpi_card(
                label="S&P SL20 Index",
                value="Unavailable",
                subtext="Populates when index CSV loads (not in repo)",
                badge_html='<span class="cse-badge-pill cse-badge-muted">No Index CSV</span>',
                icon_html='<span style="color:#64748b;">&#9634;</span>',
            )
    with c3:
        if focus_fc is not None:
            is_up = focus_fc["direction_label"] == "UP"
            _render_kpi_card(
                label="Predicted UP",
                value=f"{1 if is_up else 0} / 1",
                delta_html=_direction_badge_html(focus_fc["direction_label"]),
                subtext=f"{focus_fc['symbol']} P(UP): {focus_fc['prob_up']:.1%} • Conf: {focus_fc['confidence_score']:.1%}",
                icon_html='<span style="color:#2dd4bf;">&#8599;</span>',
            )
        else:
            _render_kpi_card(
                label="Predicted UP",
                value=f"{n_up} / {n_stocks}",
                delta_html=f'<span class="cse-kpi-delta-pos">{up_pct:.1f}%</span>',
                subtext="Next-day ML signal breadth",
                icon_html='<span style="color:#2dd4bf;">&#8599;</span>',
            )
    with c4:
        if focus_fc is not None:
            _render_kpi_card(
                label="Avg. Predicted Risk",
                value=f"{focus_fc['predicted_risk_range']:.4f}",
                delta_html=_risk_tier_badge_html(focus_fc["risk_level"]),
                subtext=f"{focus_fc['symbol']} range ({focus_fc['predicted_risk_range_pct']:.2f}% of Close)",
                icon_html='<span style="color:#fbbf24;">&#9672;</span>',
            )
        else:
            _render_kpi_card(
                label="Avg. Predicted Risk",
                value=f"{avg_risk:.4f}",
                delta_html=_risk_tier_badge_html(avg_risk_tier),
                subtext="Intraday range (High - Low) / Close",
                icon_html='<span style="color:#fbbf24;">&#9672;</span>',
            )

    st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        _render_html(
            """
            <div class="cse-panel-header">
                <div class="cse-panel-title">
                    Market Trend &amp; Historical Price
                    <span class="cse-badge-pill">Plotly Interactive</span>
                </div>
            </div>
            <div class="cse-panel-sub">
                Historical closing trajectory (LKR) for the selected S&amp;P SL20 constituent from cleaned CSE OHLCV CSVs.
            </div>
            """
        )

        label_map = {f"{f['symbol']} — {f['name']}": f["symbol"] for f in forecasts}
        all_labels = list(label_map.keys())
        default_sym = focus_sym or st.session_state.get("selected_symbol", "JKH")
        expected_lbl = next((lbl for lbl in all_labels if lbl.startswith(f"{default_sym} —")), all_labels[0])
        if "mo_chart_series" not in st.session_state or st.session_state["mo_chart_series"] not in all_labels:
            st.session_state["mo_chart_series"] = expected_lbl
        elif focus_sym is not None and not st.session_state["mo_chart_series"].startswith(f"{focus_sym} —"):
            st.session_state["mo_chart_series"] = expected_lbl

        col_sel, col_tf = st.columns([2.2, 1.8])
        with col_sel:
            selected_lbl = st.selectbox(
                "Select Series",
                options=all_labels,
                label_visibility="collapsed",
                key="mo_chart_series",
                on_change=_on_mo_chart_series_change,
            )
            chart_sym = label_map[selected_lbl]
            st.session_state["selected_symbol"] = chart_sym
        with col_tf:
            if "mo_timeframe" not in st.session_state:
                st.session_state["mo_timeframe"] = "6M"
            tf_cols = st.columns(5)
            for idx, tf_opt in enumerate(["1M", "3M", "6M", "1Y", "ALL"]):
                is_active = st.session_state["mo_timeframe"] == tf_opt
                if tf_cols[idx].button(
                    tf_opt,
                    key=f"mo_tf_{tf_opt}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    st.session_state["mo_timeframe"] = tf_opt
                    st.rerun()

        df_win = _filter_by_window(cached_price_history(chart_sym), st.session_state["mo_timeframe"])
        period_high = float(df_win["High"].max()) if not df_win.empty else 0.0
        period_low = float(df_win["Low"].min()) if not df_win.empty else 0.0
        first_close = float(df_win["Close"].iloc[0]) if not df_win.empty else 0.0
        last_close = float(df_win["Close"].iloc[-1]) if not df_win.empty else 0.0
        period_ret = ((last_close - first_close) / first_close * 100.0) if first_close > 0 else 0.0
        ret_cls = "pos" if period_ret >= 0 else "neg"
        company_name = next((f["name"] for f in forecasts if f["symbol"] == chart_sym), chart_sym)

        _render_html(
            f"""
            <div class="cse-series-bar">
                <span>Series: <span class="teal">{chart_sym} — {company_name}</span></span>
                <span>Period High: <span class="mono">LKR {period_high:,.2f}</span></span>
                <span>Period Low: <span class="mono">LKR {period_low:,.2f}</span></span>
                <span>Period Return: <span class="{ret_cls}">{period_ret:+.2f}%</span></span>
            </div>
            """
        )
        st.plotly_chart(
            build_market_trend_area_chart(df_win, chart_sym, company_name),
            width="stretch",
            config={"displayModeBar": False},
        )

    displayed_forecasts = [focus_fc] if focus_fc is not None else forecasts

    st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        tbl_left, tbl_right = st.columns([4.2, 1.3])
        with tbl_left:
            if focus_fc is not None:
                tbl_sub = (
                    f"Filtered to {focus_fc['symbol']} — {focus_fc['name']} (1 of {n_stocks} SL20 equities). "
                    f"Actual latest close ({focus_fc['latest_date']}) with live Random Forest direction &amp; HAR risk estimates."
                )
            else:
                tbl_sub = (
                    f"All {n_stocks} CSE S&amp;P SL20 research universe equities. "
                    f"Actual latest close ({sync_date}) with live Random Forest direction &amp; HAR risk estimates."
                )
            _render_html(
                f"""
                <div class="cse-panel-title">Tracked Stock Performance &amp; Signals</div>
                <div class="cse-panel-sub" style="margin-bottom:8px;">{tbl_sub}</div>
                """
            )
        with tbl_right:
            export_columns = [
                "SYMBOL",
                "COMPANY NAME",
                "CLOSE (LKR)",
                "DAILY CHANGE",
                "PREDICTED DIRECTION",
                "PREDICTED RISK",
                "CONFIDENCE",
            ]
            export_rows = [
                [
                    f["symbol"],
                    f["name"],
                    f"{float(f['latest_close_lkr']):.2f}",
                    f"{float(f['daily_change_pct']):+.2f}%",
                    f["direction_label"],
                    f"{float(f['predicted_risk_range']):.4f}",
                    f"{float(f['confidence_score']) * 100.0:.1f}%",
                ]
                for f in displayed_forecasts
            ]
            csv_name = (
                f"sl20_tracked_stock_signals_{focus_fc['symbol']}_{sync_date}.csv"
                if focus_fc is not None
                else f"sl20_tracked_stock_signals_{sync_date}.csv"
            )
            _render_client_csv_export_button(
                label="Export Table CSV",
                columns=export_columns,
                rows=export_rows,
                filename=csv_name,
            )
        _render_signals_table(displayed_forecasts)

    st.markdown('<div class="cse-section-heading">Market Insights</div>', unsafe_allow_html=True)
    strongest = max(forecasts, key=lambda f: f["daily_change_pct"])
    weakest = min(forecasts, key=lambda f: f["daily_change_pct"])
    highest_risk = max(forecasts, key=lambda f: f["predicted_risk_range"])
    up_tickers = [f["symbol"] for f in forecasts if f["direction_label"] == "UP"]
    up_preview = ", ".join(up_tickers[:4]) + ("..." if len(up_tickers) > 4 else "")

    i1, i2, i3, i4 = st.columns(4)
    with i1:
        _render_insight_card(
            title="Strongest Performer",
            icon_html='<span style="color:#10b981;">&#8593;</span>',
            headline_left=strongest["symbol"],
            headline_right_html=f'<span class="cse-kpi-delta-pos">{strongest["daily_change_pct"]:+.2f}%</span>',
            description=f"{strongest['name']} led daily moves at LKR {strongest['latest_close_lkr']:,.2f} close.",
        )
    with i2:
        _render_insight_card(
            title="Weakest Performer",
            icon_html='<span style="color:#f87171;">&#8595;</span>',
            headline_left=weakest["symbol"],
            headline_right_html=f'<span class="cse-kpi-delta-neg">{weakest["daily_change_pct"]:+.2f}%</span>',
            description=f"{weakest['name']} closed at LKR {weakest['latest_close_lkr']:,.2f}.",
        )
    with i3:
        risk_color = "#f87171" if highest_risk["risk_level"] == "High" else "#fbbf24"
        _render_insight_card(
            title="Highest Predicted Risk",
            icon_html='<span style="color:#fbbf24;">&#9888;</span>',
            headline_left=highest_risk["symbol"],
            headline_right_html=(
                f'<span style="color:{risk_color};font-family:\'JetBrains Mono\',monospace;'
                f'font-weight:700;font-size:15px;">{highest_risk["predicted_risk_range"]:.4f}</span>'
            ),
            description=f"Elevated intraday volatility forecast ({highest_risk['risk_level']} tier, {highest_risk['predicted_risk_range_pct']:.2f}% range).",
        )
    with i4:
        up_summary = (
            f"<strong style='color:#10b981;'>{n_up} of {n_stocks}</strong> SL20 equities show next-day "
            f"<strong style='color:#2dd4bf;'>UP</strong> signals ({up_preview})."
            if n_up > 0
            else f"0 of {n_stocks} SL20 equities show next-day UP signals."
        )
        _render_insight_card(
            title="Model Signal Summary",
            icon_html='<span style="color:#2dd4bf;">&#9673;</span>',
            headline_left="",
            headline_right_html="",
            description=up_summary,
            foot_note="Research output only — not financial advice.",
        )


def _render_individual_stock(forecasts: list[dict[str, Any]], sync_date: str) -> None:
    _render_page_header(
        title="Individual Stock Analysis",
        badge_text="Technical & ML Profile",
        subtitle="Detailed OHLCV price action, moving averages, next-day ML predictions, and structural break history.",
        sync_date=sync_date,
    )

    label_map = {f"{f['symbol']} — {f['name']}": f["symbol"] for f in forecasts}
    labels = list(label_map.keys())
    default_sym = st.session_state.get("selected_symbol", "JKH")
    default_idx = next((i for i, l in enumerate(labels) if l.startswith(f"{default_sym} —")), 0)

    c_sel, c_win, c_style, c_ma = st.columns([2.2, 1.3, 1.2, 1.0])
    with c_sel:
        chosen_lbl = st.selectbox("Select S&P SL20 Stock", options=labels, index=default_idx, key="ind_stock_sel")
        symbol = label_map[chosen_lbl]
        st.session_state["selected_symbol"] = symbol
    with c_win:
        window = st.selectbox("Window", options=["1M", "3M", "6M", "1Y", "3Y", "ALL"], index=3, key="ind_win")
    with c_style:
        chart_type = st.selectbox("Chart Style", options=["Candlestick", "Line"], index=0, key="ind_style")
    with c_ma:
        show_ma = st.toggle("10D & 30D MA", value=True, key="ind_ma")

    fc = get_latest_forecast(symbol)
    df_win = _filter_by_window(cached_price_history(symbol), window)
    chg = float(fc["daily_change_pct"])
    chg_cls = "cse-kpi-delta-pos" if chg >= 0 else "cse-kpi-delta-neg"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi_card(
            label=f"{symbol} Latest Close",
            value=f"LKR {fc['latest_close_lkr']:,.2f}",
            delta_html=f'<span class="{chg_cls}">{chg:+.2f}%</span>',
            subtext=f"Vol: {fc['latest_volume']:,} • Date: {fc['latest_date']}",
            icon_html='<span style="color:#2dd4bf;">&#9650;</span>',
        )
    with k2:
        _render_kpi_card(
            label="Next-Day Direction",
            value=fc["direction_label"],
            delta_html=_direction_badge_html(fc["direction_label"]),
            subtext=f"Random Forest P(UP) = {fc['prob_up']:.1%}",
            icon_html='<span style="color:#10b981;">&#8599;</span>',
        )
    with k3:
        _render_kpi_card(
            label="Model Confidence",
            value=f"{fc['confidence_score']:.1%}",
            icon_html='<span style="color:#38bdf8;">&#9673;</span>',
        )
    with k4:
        _render_kpi_card(
            label="HAR Intraday Risk",
            value=f"{fc['predicted_risk_range']:.4f}",
            delta_html=_risk_tier_badge_html(fc["risk_level"]),
            subtext=f"Expected range: {fc['predicted_risk_range_pct']:.2f}% of Close",
            icon_html='<span style="color:#fbbf24;">&#9672;</span>',
        )

    st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<div class="cse-panel-title">{fc["name"]} ({symbol}) — Price &amp; Volume Trajectory</div>'
            f'<div class="cse-panel-sub">Cleaned CSE trading history ({df_win["Date"].min().strftime("%Y-%m-%d")} to {df_win["Date"].max().strftime("%Y-%m-%d")}, {len(df_win)} trading days).</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_price_chart(df_win, symbol, chart_type=chart_type, show_ma=show_ma), width="stretch")

    left_col, right_col = st.columns([1.2, 1.0])
    with left_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="cse-panel-title">Latest Stationary Model Inputs ({fc["latest_feature_date"]})</div>'
                '<div class="cse-panel-sub">Strictly causal features computed within the active regime without look-ahead leakage.</div>',
                unsafe_allow_html=True,
            )
            feat_rows = [
                {"Feature": k, "Track": "Direction (12)", "Value": f"{v:.6f}"}
                for k, v in fc["latest_dir_features"].items()
            ] + [
                {"Feature": k, "Track": "HAR Risk (3)", "Value": f"{v:.6f}"}
                for k, v in fc["latest_risk_features"].items()
            ]
            st.dataframe(pd.DataFrame(feat_rows), width="stretch", hide_index=True, height=340)

    with right_col:
        with st.container(border=True):
            events = load_cleaning_breaks().get(symbol, [])
            st.markdown(
                f'<div class="cse-panel-title">Structural Break &amp; Regime Log ({len(events)} breaks)</div>'
                '<div class="cse-panel-sub">Calendar gaps >= 6 days or |return| >= 50% trigger a 30-row post-break purge.</div>',
                unsafe_allow_html=True,
            )
            if events:
                ev_df = pd.DataFrame(events).rename(
                    columns={"date": "Break Date", "reason": "Reason", "gap_days": "Gap (Days)", "ret_pct": "Return (%)"}
                )
                st.dataframe(ev_df, width="stretch", hide_index=True, height=340)
            else:
                st.info("No structural breaks flagged for this ticker.")


def _render_ai_predictions(forecasts: list[dict[str, Any]], sync_date: str) -> None:
    _render_page_header(
        title="AI Predictions",
        badge_text="RF + HAR Inference",
        subtitle="Next-day trading direction probabilities (UP vs. NOT-UP) and HAR intraday range forecasts across all 11 S&P SL20 equities.",
        sync_date=sync_date,
    )

    n_up = sum(1 for f in forecasts if f["direction_label"] == "UP")
    n_notup = len(forecasts) - n_up
    highest_conf = max(forecasts, key=lambda f: f["confidence_score"])
    mean_p_up = sum(float(f["prob_up"]) for f in forecasts) / len(forecasts)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi_card("UP Signals", f"{n_up} / {len(forecasts)}", "Random Forest P(UP) >= 50%")
    with k2:
        _render_kpi_card("NOT-UP Signals", f"{n_notup} / {len(forecasts)}", "Random Forest P(UP) < 50%")
    with k3:
        _render_kpi_card("Mean P(UP)", f"{mean_p_up:.1%}", "Cross-universe direction probability")
    with k4:
        _render_kpi_card(
            "Highest Confidence",
            f"{highest_conf['symbol']} ({highest_conf['confidence_score']:.1%})",
            f"Signal: {highest_conf['direction_label']}",
        )

    st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
    col_chart, col_detail = st.columns([1.3, 1.0])
    with col_chart:
        with st.container(border=True):
            st.markdown(
                '<div class="cse-panel-title">Next-Day Direction Probability P(UP) Ranking</div>'
                '<div class="cse-panel-sub">Dashed line indicates the 50% decision boundary.</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(build_direction_prob_chart(forecasts), width="stretch")

    with col_detail:
        with st.container(border=True):
            st.markdown(
                '<div class="cse-panel-title">Signal Inspector &amp; Model Parameters</div>'
                '<div class="cse-panel-sub">Inspect tuned Random Forest parameters &amp; train/test dates.</div>',
                unsafe_allow_html=True,
            )
            sig_filter = st.radio("Filter Signal", options=["All", "UP", "NOT-UP"], horizontal=True, key="ai_pred_filter")
            filtered = forecasts if sig_filter == "All" else [f for f in forecasts if f["direction_label"] == sig_filter]
            sel_opts = [f"{f['symbol']} — {f['name']}" for f in filtered] or [f"{f['symbol']} — {f['name']}" for f in forecasts]
            picked = st.selectbox("Inspect Stock", options=sel_opts, key="ai_pred_inspect")
            sym = picked.split(" — ")[0].strip()
            fc = next(f for f in forecasts if f["symbol"] == sym)
            dir_m = fc["frozen_metrics"]["direction"]
            params = dir_m["best_params"]

            _render_html(
                f"""
                <div class="cse-series-bar" style="flex-direction:column;align-items:flex-start;gap:8px;">
                    <div><strong>{fc['symbol']}</strong> — {fc['name']} &nbsp; {_direction_badge_html(fc['direction_label'])} &nbsp; {_risk_tier_badge_html(fc['risk_level'])}</div>
                    <div>P(UP): <span class="mono">{fc['prob_up']:.2%}</span> &nbsp;|&nbsp; Confidence: <span class="mono">{fc['confidence_score']:.2%}</span> &nbsp;|&nbsp; HAR Range: <span class="mono">{fc['predicted_risk_range_pct']:.2f}%</span></div>
                    <div>Train Split: <span class="mono">{dir_m['train_start']} → {dir_m['train_end']}</span> ({dir_m['n_train']}d, 10d embargo)</div>
                    <div>Hold-Out Test: <span class="mono">{dir_m['test_start']} → {dir_m['test_end']}</span> ({dir_m['n_test']}d)</div>
                    <div>RF Best Params: <span class="mono">trees={params['n_estimators']}, depth={params['max_depth']}, min_leaf={params['min_samples_leaf']}</span></div>
                </div>
                """
            )

    with st.container(border=True):
        st.markdown(
            '<div class="cse-panel-title">Filtered Forecast Matrix</div>'
            f'<div class="cse-panel-sub">Live model outputs generated from latest feature row up to {sync_date}.</div>',
            unsafe_allow_html=True,
        )
        if filtered:
            _render_signals_table(filtered)
        else:
            st.info(f"No stocks currently match filter '{sig_filter}'.")


def _render_risk_analysis(forecasts: list[dict[str, Any]], sync_date: str) -> None:
    _render_page_header(
        title="Risk Analysis",
        badge_text="HAR Volatility (H2)",
        subtitle="Next-day intraday range forecasts (High - Low) / Close using Heterogeneous Autoregressive (HAR) OLS models.",
        sync_date=sync_date,
    )

    sorted_risk = sorted(forecasts, key=lambda f: f["predicted_risk_range"], reverse=True)
    highest = sorted_risk[0]
    lowest = sorted_risk[-1]
    n_high = sum(1 for f in forecasts if f["risk_level"] == "High")
    n_med = sum(1 for f in forecasts if f["risk_level"] == "Medium")
    n_low = sum(1 for f in forecasts if f["risk_level"] == "Low")
    avg_risk = sum(float(f["predicted_risk_range"]) for f in forecasts) / len(forecasts)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi_card(
            "Highest Risk Ticker",
            highest["symbol"],
            f"Range: {highest['predicted_risk_range']:.4f} ({highest['predicted_risk_range_pct']:.2f}%)",
            delta_html=_risk_tier_badge_html(highest["risk_level"]),
        )
    with k2:
        _render_kpi_card(
            "Lowest Risk Ticker",
            lowest["symbol"],
            f"Range: {lowest['predicted_risk_range']:.4f} ({lowest['predicted_risk_range_pct']:.2f}%)",
            delta_html=_risk_tier_badge_html(lowest["risk_level"]),
        )
    with k3:
        _render_kpi_card("Universe Mean Risk", f"{avg_risk:.4f}", f"Average expected intraday range: {avg_risk * 100:.2f}%")
    with k4:
        _render_kpi_card("Tier Distribution", f"{n_high}H / {n_med}M / {n_low}L", "Train-only quantile thresholds (33rd / 67th)")

    st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
    col_l, col_r = st.columns([1.25, 1.0])
    with col_l:
        with st.container(border=True):
            st.markdown(
                '<div class="cse-panel-title">Cross-Stock Next-Day Risk Ranking</div>'
                '<div class="cse-panel-sub">Sorted by HAR predicted intraday range ratio (High - Low) / Close.</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(build_risk_ranking_chart(forecasts), width="stretch")

    with col_r:
        with st.container(border=True):
            st.markdown(
                '<div class="cse-panel-title">HAR OLS Coefficients &amp; Volatility Inputs</div>'
                '<div class="cse-panel-sub">Daily (1D), Weekly (5D), and Monthly (22D) volatility persistence across all 11 stocks.</div>',
                unsafe_allow_html=True,
            )
            rows = []
            for fc in sorted_risk:
                rm = fc["frozen_metrics"]["risk"]
                coefs = rm["har_coefs"]
                feats = fc["latest_risk_features"]
                rows.append(
                    {
                        "Symbol": fc["symbol"],
                        "Pred Range": round(fc["predicted_risk_range"], 4),
                        "Tier": fc["risk_level"],
                        "1D (har_d)": round(feats["har_d"], 4),
                        "5D (har_w)": round(feats["har_w"], 4),
                        "22D (har_m)": round(feats["har_m"], 4),
                        "β_d": round(coefs["har_d"], 3),
                        "β_w": round(coefs["har_w"], 3),
                        "β_m": round(coefs["har_m"], 3),
                        "OOS R²": round(rm["har_r2_vs_hist"], 3),
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=390)

    with st.container(border=True):
        st.markdown(
            '<div class="cse-panel-title">Training vs. Hold-Out Range &amp; Diebold–Mariano Significance</div>'
            '<div class="cse-panel-sub">All 11 stocks achieve statistically significant HAR volatility forecast improvements over historical mean (Holm p &lt; 0.05).</div>',
            unsafe_allow_html=True,
        )
        stat_rows = []
        for fc in sorted_risk:
            rm = fc["frozen_metrics"]["risk"]
            sr = fc["summary_row"]
            stat_rows.append(
                {
                    "Symbol": fc["symbol"],
                    "Company": fc["name"],
                    "Train Mean Range": f"{rm['train_mean_range']:.4f}",
                    "Test Mean Range": f"{rm['test_mean_range']:.4f}",
                    "Q33 Threshold": f"{fc['risk_quantiles']['q33']:.4f}",
                    "Q67 Threshold": f"{fc['risk_quantiles']['q67']:.4f}",
                    "HAR OOS R² (vs Hist)": f"{rm['har_r2_vs_hist']:.4f}",
                    "HAR OOS R² (vs 22D)": f"{rm['har_r2_vs_m22']:.4f}",
                    "Spearman ρ": f"{rm['spearman_har']:.3f}",
                    "DM Stat (vs Hist)": f"{rm['dm_har_vs_hist']['dm_stat']:.2f}",
                    "Holm p (vs Hist)": f"{sr.get('har_dm_hist_p_holm', float('nan')):.4f}",
                }
            )
        st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)


def _render_model_performance(
    forecasts: list[dict[str, Any]],
    summary_df: pd.DataFrame,
    sync_date: str,
) -> None:
    _render_page_header(
        title="Model Performance",
        badge_text="Leakage-Controlled",
        subtitle="Chronological 80/20 split with 10-trading-day embargo, TimeSeriesSplit(5) CV, and Holm–Bonferroni testing.",
        sync_date=sync_date,
    )

    n_dir_sig = int((summary_df["dir_p_holm"] < 0.05).sum())
    n_risk_sig = int((summary_df["har_dm_hist_p_holm"] < 0.05).sum())
    median_har_r2 = float(summary_df["har_r2_vs_hist"].median())
    mean_rf_acc = float(summary_df["rf_acc"].mean())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi_card("Direction Significant", f"{n_dir_sig} / {len(summary_df)}", "One-sided Binomial + Holm p < 0.05")
    with k2:
        _render_kpi_card("HAR Risk Significant", f"{n_risk_sig} / {len(summary_df)}", "Diebold–Mariano HAC + Holm p < 0.05")
    with k3:
        _render_kpi_card("Median HAR OOS R²", f"{median_har_r2:.3f}", "Volatility clustering vs. historical mean")
    with k4:
        _render_kpi_card("Mean RF Hold-Out Acc", f"{mean_rf_acc:.1%}", "Near-random walk once leakage removed")

    st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            '<div class="cse-panel-title">Cross-Stock Hold-Out Benchmark Comparison (11 Stocks)</div>'
            '<div class="cse-panel-sub">Random Forest Direction accuracy vs. Majority baseline and HAR Out-of-Sample R² across the S&amp;P SL20 universe.</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_all_stocks_comparison_chart(summary_df), width="stretch")

    label_map = {f"{f['symbol']} — {f['name']}": f["symbol"] for f in forecasts}
    labels = list(label_map.keys())
    default_sym = st.session_state.get("selected_symbol", "JKH")
    default_idx = next((i for i, l in enumerate(labels) if l.startswith(f"{default_sym} —")), 0)

    chosen_lbl = st.selectbox("Inspect Stock Hold-Out Validation", options=labels, index=default_idx, key="mp_stock_sel")
    sym = label_map[chosen_lbl]
    st.session_state["selected_symbol"] = sym
    fc = next(f for f in forecasts if f["symbol"] == sym)
    dir_m = fc["frozen_metrics"]["direction"]
    risk_m = fc["frozen_metrics"]["risk"]
    sr = fc["summary_row"]

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown(
                f'<div class="cse-panel-title">{sym} — Direction Benchmarks (H1)</div>'
                f'<div class="cse-panel-sub">Wilson 95% CI: [{dir_m["rf_acc_ci_low"]:.1%}, {dir_m["rf_acc_ci_high"]:.1%}] | Binomial raw p = {_format_p(dir_m["dir_p_raw"])} | Holm p = {_format_p(sr.get("dir_p_holm", float("nan")))}</div>',
                unsafe_allow_html=True,
            )
            dir_table = pd.DataFrame(
                [
                    {"Model": "Random Forest (Tuned)", "Hold-Out Acc": f"{dir_m['rf_test_acc']:.2%}", "Balanced Acc": f"{dir_m['rf_bal_acc']:.2%}", "MCC": f"{dir_m['rf_mcc']:.3f}"},
                    {"Model": "Majority Class Baseline", "Hold-Out Acc": f"{dir_m['maj_acc_train_rule']:.2%}", "Balanced Acc": "50.00%", "MCC": "0.000"},
                    {"Model": "Previous-Day Direction", "Hold-Out Acc": f"{dir_m['prev_day_acc']:.2%}", "Balanced Acc": f"{dir_m['prev_day_bal_acc']:.2%}", "MCC": f"{dir_m['prev_day_mcc']:.3f}"},
                    {"Model": "Logistic Regression", "Hold-Out Acc": f"{dir_m['lr_acc']:.2%}", "Balanced Acc": f"{dir_m['lr_bal_acc']:.2%}", "MCC": f"{dir_m['lr_mcc']:.3f}"},
                ]
            )
            st.dataframe(dir_table, width="stretch", hide_index=True)

    with right:
        with st.container(border=True):
            st.markdown(
                f'<div class="cse-panel-title">{sym} — Risk / Volatility Benchmarks (H2)</div>'
                f'<div class="cse-panel-sub">HAR vs. Hist DM = {risk_m["dm_har_vs_hist"]["dm_stat"]:.2f} (Holm p = {_format_p(sr.get("har_dm_hist_p_holm", float("nan")))}) | vs. 22D Holm p = {_format_p(sr.get("har_dm_m22_p_holm", float("nan")))}</div>',
                unsafe_allow_html=True,
            )
            risk_table = pd.DataFrame(
                [
                    {"Model": "HAR (OLS)", "OOS R² vs Hist": f"{risk_m['har_r2_vs_hist']:.4f}", "OOS R² vs 22D": f"{risk_m['har_r2_vs_m22']:.4f}", "Spearman ρ": f"{risk_m['spearman_har']:.3f}"},
                    {"Model": "Random Forest Regressor", "OOS R² vs Hist": f"{risk_m['rf_r2_vs_hist']:.4f}", "OOS R² vs 22D": f"{risk_m['rf_r2_vs_m22']:.4f}", "Spearman ρ": f"{risk_m['spearman_rf']:.3f}"},
                    {"Model": "22-Day Rolling Mean", "OOS R² vs Hist": f"{risk_m['m22_r2_vs_hist']:.4f}", "OOS R² vs 22D": "0.0000", "Spearman ρ": f"{risk_m['spearman_m22']:.3f}"},
                    {"Model": "Previous-Day Range", "OOS R² vs Hist": f"{risk_m['prev_r2_vs_hist']:.4f}", "OOS R² vs 22D": "—", "Spearman ρ": "—"},
                ]
            )
            st.dataframe(risk_table, width="stretch", hide_index=True)

    c_fi, c_cm = st.columns([1.3, 1.0])
    with c_fi:
        with st.container(border=True):
            st.plotly_chart(build_feature_importance_chart(dir_m["permutation_importance"]), width="stretch")
    with c_cm:
        with st.container(border=True):
            st.plotly_chart(build_confusion_matrix_chart(dir_m["confusion_matrix"], dir_m["confusion_matrix_labels"]), width="stretch")

    with st.container(border=True):
        h_left, h_right = st.columns([4.0, 1.4])
        with h_left:
            st.markdown(
                '<div class="cse-panel-title">Full 11-Stock Hold-Out Benchmark Table</div>'
                '<div class="cse-panel-sub">Frozen evaluation metrics across all 11 S&amp;P SL20 constituents.</div>',
                unsafe_allow_html=True,
            )
        with h_right:
            st.download_button(
                label="Download Summary CSV",
                data=summary_df.to_csv(index=False).encode("utf-8"),
                file_name="cse_sp_sl20_summary_11_stocks.csv",
                mime="text/csv",
                width="stretch",
            )

        display_df = summary_df[
            [
                "symbol", "name", "n_train_dir", "n_test_dir", "rf_acc",
                "maj_acc", "rf_bal_acc", "dir_p_holm", "har_r2_vs_hist",
                "har_dm_hist_p_holm", "spearman_har",
            ]
        ].rename(
            columns={
                "symbol": "Ticker",
                "name": "Company",
                "n_train_dir": "Train Days",
                "n_test_dir": "Test Days",
                "rf_acc": "RF Acc",
                "maj_acc": "Majority Acc",
                "rf_bal_acc": "RF Bal Acc",
                "dir_p_holm": "Dir Holm p",
                "har_r2_vs_hist": "HAR OOS R²",
                "har_dm_hist_p_holm": "HAR DM Holm p",
                "spearman_har": "HAR Spearman ρ",
            }
        )
        st.dataframe(
            display_df.style.format(
                {
                    "RF Acc": "{:.2%}",
                    "Majority Acc": "{:.2%}",
                    "RF Bal Acc": "{:.2%}",
                    "Dir Holm p": "{:.4f}",
                    "HAR OOS R²": "{:.4f}",
                    "HAR DM Holm p": "{:.4f}",
                    "HAR Spearman ρ": "{:.3f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )


def _render_data_explorer(forecasts: list[dict[str, Any]], sync_date: str) -> None:
    _render_page_header(
        title="Data Explorer",
        badge_text="CSE Datasets",
        subtitle="Explore cleaned CSE OHLCV histories, engineered stationary ML features, and pipeline audit logs.",
        sync_date=sync_date,
    )

    dataset_options = [
        "Cleaned OHLCV Price History",
        "Processed Direction Features (12 features + y_dir)",
        "Processed Risk Features (HAR + y_risk)",
        "Audit Summary (11 Stocks)",
        "Cleaning & Purge Summary",
        "Train / Embargo / Test Split Summary",
        "Feature Engineering Summary",
    ]
    label_map = {f"{f['symbol']} — {f['name']}": f["symbol"] for f in forecasts}
    labels = list(label_map.keys())
    default_sym = st.session_state.get("selected_symbol", "JKH")
    default_idx = next((i for i, l in enumerate(labels) if l.startswith(f"{default_sym} —")), 0)

    c1, c2, c3 = st.columns([1.8, 1.8, 1.0])
    with c1:
        dataset_choice = st.selectbox("Dataset", options=dataset_options, key="de_dataset")
    with c2:
        is_per_stock = dataset_choice in dataset_options[:3]
        chosen_lbl = st.selectbox("Stock", options=labels, index=default_idx, disabled=not is_per_stock, key="de_stock")
        symbol = label_map[chosen_lbl]
    with c3:
        max_rows = st.selectbox("Rows to Display", options=[50, 100, 250, 500, 1000, "All"], index=1, key="de_rows")

    if dataset_choice == "Cleaned OHLCV Price History":
        df = cached_price_history(symbol).sort_values("Date", ascending=False)
        file_slug = f"{symbol}_cleaned_ohlcv.csv"
    elif dataset_choice == "Processed Direction Features (12 features + y_dir)":
        df = load_processed_dataset(symbol, kind="dir").sort_values("Date", ascending=False)
        file_slug = f"{symbol}_dir_features.csv"
    elif dataset_choice == "Processed Risk Features (HAR + y_risk)":
        df = load_processed_dataset(symbol, kind="risk").sort_values("Date", ascending=False)
        file_slug = f"{symbol}_risk_features.csv"
    elif dataset_choice == "Audit Summary (11 Stocks)":
        df = load_audit_table("audit_summary")
        file_slug = "audit_summary.csv"
    elif dataset_choice == "Cleaning & Purge Summary":
        df = load_audit_table("cleaning_summary")
        file_slug = "cleaning_summary.csv"
    elif dataset_choice == "Train / Embargo / Test Split Summary":
        df = load_audit_table("split_summary")
        file_slug = "split_summary.csv"
    else:
        df = load_audit_table("feature_summary")
        file_slug = "feature_summary.csv"

    date_span = (
        f"{pd.to_datetime(df['Date']).min().strftime('%Y-%m-%d')} → {pd.to_datetime(df['Date']).max().strftime('%Y-%m-%d')}"
        if "Date" in df.columns and not df.empty
        else "Cross-Universe (11 Stocks)"
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        _render_kpi_card("Rows", f"{len(df):,}", "Records in selected dataset")
    with m2:
        _render_kpi_card("Columns", str(len(df.columns)), "Features / fields available")
    with m3:
        _render_kpi_card("Coverage", date_span, "Cleaned & leakage-controlled range")

    st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        top_l, top_r = st.columns([4.0, 1.3])
        with top_l:
            st.markdown(
                f'<div class="cse-panel-title">{dataset_choice}</div>'
                '<div class="cse-panel-sub">Sorted most recent first where Date is present.</div>',
                unsafe_allow_html=True,
            )
        with top_r:
            st.download_button(
                label="Export CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name=file_slug,
                mime="text/csv",
                width="stretch",
            )
        view_df = df if max_rows == "All" else df.head(int(max_rows))
        st.dataframe(view_df, width="stretch", hide_index=True, height=440)


def _render_settings(sync_date: str) -> None:
    _render_page_header(
        title="Settings",
        badge_text="Frozen Protocol",
        subtitle="Pre-registered research configuration (configs/protocol.yaml), model cache artifacts, and validation controls.",
        sync_date=sync_date,
    )

    cfg = load_protocol()
    catalog = get_stock_catalog()
    cached_count = sum(1 for item in catalog if (MODELS_DIR / f"{item['symbol']}_models.joblib").exists())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi_card("Train Split", f"{int(cfg['split']['train_fraction'] * 100)}%", "Chronological training fraction")
    with k2:
        _render_kpi_card("Embargo Gap", f"{cfg['split']['embargo_gap_days']} days", "Strictly dropped before test")
    with k3:
        _render_kpi_card("CV Splits", str(cfg["split"]["cv_splits"]), "TimeSeriesSplit inside training")
    with k4:
        _render_kpi_card("Cached Models", f"{cached_count} / {len(catalog)}", "Joblib model bundles on disk")

    st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            st.markdown(
                '<div class="cse-panel-title">Study &amp; Cleaning Protocol</div>'
                '<div class="cse-panel-sub">Frozen rules from configs/protocol.yaml (read-only).</div>',
                unsafe_allow_html=True,
            )
            study = cfg["study"]
            clean = cfg["cleaning"]
            st.markdown(
                f"""
                - **Title:** {study['title']}
                - **Universe:** {study['universe_source']} (`seed = {study['selection_seed']}`)
                - **Currency:** {study['currency']} (`min_trading_days = {study['min_trading_days']}`)
                - **Zero-Volume Flat Rows Dropped:** `{clean['drop_zero_volume_flat']}`
                - **Break Calendar Gap Threshold:** `>= {clean['break_min_calendar_gap_days']} days`
                - **Break Return Jump Threshold:** `>= {int(clean['break_min_abs_return'] * 100)}%`
                - **Post-Break Purge Window:** `{clean['post_break_purge_rows']} trading rows`
                - **Multiple Testing Adjustment:** `{cfg['statistics']['multiple_testing'].title()}` (`alpha = {cfg['statistics']['alpha']}`)
                """
            )

    with col_r:
        with st.container(border=True):
            st.markdown(
                '<div class="cse-panel-title">Model Features &amp; Cache Management</div>'
                '<div class="cse-panel-sub">All cached models fit strictly on the chronological training split (never hold-out data).</div>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**Direction Features (12):** `{', '.join(cfg['features']['direction'])}`")
            st.markdown(f"**HAR Risk Features (3):** `{', '.join(cfg['features']['risk_har'])}`")

            cache_rows = []
            for item in catalog:
                sym = item["symbol"]
                p = MODELS_DIR / f"{sym}_models.joblib"
                cache_rows.append(
                    {
                        "Symbol": sym,
                        "Artifact": f"{sym}_models.joblib",
                        "Status": "Cached" if p.exists() else "Not Cached",
                        "Size (KB)": round(p.stat().st_size / 1024.0, 1) if p.exists() else 0.0,
                    }
                )
            st.dataframe(pd.DataFrame(cache_rows), width="stretch", hide_index=True, height=260)

            if st.button("Rebuild All 11 Cached Models (Train-Split Only)", type="primary"):
                with st.spinner("Fitting Direction RF & HAR Risk models on training splits..."):
                    for item in catalog:
                        train_or_load_models(item["symbol"], force_retrain=True)
                    st.cache_data.clear()
                st.success("All 11 model bundles rebuilt cleanly from training splits.")
                st.rerun()


# ---------------------------------------------------------------------------
# Entrypoint & Sidebar Navigation
# ---------------------------------------------------------------------------
def main() -> None:
    _inject_custom_css()

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Market Overview"
    if "selected_symbol" not in st.session_state:
        st.session_state["selected_symbol"] = "JKH"

    forecasts = cached_all_forecasts()
    summary_df = cached_all_summary()
    sync_date = max((f["latest_date"] for f in forecasts), default="N/A")

    with st.sidebar:
        _render_html(
            """
            <div class="cse-brand">
                <div class="cse-brand-icon">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2dd4bf" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M3 3v18h18"/><path d="M7 14l4-4 4 4 5-6"/>
                    </svg>
                </div>
                <div>
                    <div class="cse-brand-title">CSE SL20 Analytics</div>
                    <div class="cse-brand-sub">ML Forecast &amp; Risk</div>
                </div>
            </div>
            """
        )

        active_page = st.session_state["active_page"]
        for page_key, page_label, page_icon in NAV_ITEMS:
            if st.button(
                page_label,
                key=f"nav_{page_key}",
                icon=page_icon,
                type="primary" if active_page == page_key else "secondary",
                width="stretch",
            ):
                st.session_state["active_page"] = page_key
                st.rerun()

        _render_html(
            f"""
            <div class="cse-pipeline-card">
                <div class="cse-pipeline-top">
                    <span class="cse-pipeline-label">Model Pipeline</span>
                    <span class="cse-pipeline-ready"><span class="cse-dot-green"></span>Scikit-learn Ready</span>
                </div>
                <div class="cse-pipeline-meta">
                    <div><strong>Source:</strong> CSE Historical CSV</div>
                    <div><strong>Updated:</strong> {sync_date}</div>
                    <div>Academic Research Build</div>
                </div>
            </div>
            """
        )

    page = st.session_state["active_page"]
    if page == "Market Overview":
        _render_market_overview(forecasts, sync_date)
    elif page == "Individual Stock Analysis":
        _render_individual_stock(forecasts, sync_date)
    elif page == "AI Predictions":
        _render_ai_predictions(forecasts, sync_date)
    elif page == "Risk Analysis":
        _render_risk_analysis(forecasts, sync_date)
    elif page == "Model Performance":
        _render_model_performance(forecasts, summary_df, sync_date)
    elif page == "Data Explorer":
        _render_data_explorer(forecasts, sync_date)
    elif page == "Settings":
        _render_settings(sync_date)


if __name__ == "__main__":
    main()
