"""Smoke and multi-page UI tests for the CSE S&P SL20 Forecast Dashboard."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.predictor import (  # noqa: E402
    get_latest_forecast,
    get_stock_catalog,
    load_all_stocks_summary,
    load_frozen_stock_results,
    load_price_history,
)

APP_PATH = str(ROOT_DIR / "app" / "streamlit_app.py")
PAGES = [
    "Market Overview",
    "Individual Stock Analysis",
    "AI Predictions",
    "Risk Analysis",
    "Model Performance",
    "Data Explorer",
    "Settings",
]


class TestDashboardSmoke(unittest.TestCase):
    def test_catalog_has_11_stocks(self) -> None:
        catalog = get_stock_catalog()
        self.assertEqual(len(catalog), 11)
        for item in catalog:
            self.assertIn("symbol", item)
            self.assertIn("name", item)
            self.assertIn("file_stem", item)

    def test_all_11_stocks_price_history_and_forecast(self) -> None:
        catalog = get_stock_catalog()
        for item in catalog:
            sym = item["symbol"]
            with self.subTest(symbol=sym):
                df_price = load_price_history(sym)
                self.assertFalse(df_price.empty)
                for col in ["Date", "Open", "High", "Low", "Close", "Volume"]:
                    self.assertIn(col, df_price.columns)

                fc = get_latest_forecast(sym)
                self.assertEqual(fc["symbol"], sym)
                self.assertIn(fc["direction_label"], {"UP", "NOT-UP"})
                self.assertGreaterEqual(fc["prob_up"], 0.0)
                self.assertLessEqual(fc["prob_up"], 1.0)
                self.assertGreaterEqual(fc["confidence_score"], 0.5)
                self.assertLessEqual(fc["confidence_score"], 1.0)
                self.assertGreater(fc["predicted_risk_range_pct"], 0.0)
                self.assertIn(fc["risk_level"], {"Low", "Medium", "High"})
                self.assertGreater(fc["latest_close_lkr"], 0.0)

    def test_frozen_json_and_summary_keys(self) -> None:
        summary_df = load_all_stocks_summary()
        self.assertEqual(len(summary_df), 11)

        required_dir_keys = {
            "n_train",
            "n_test",
            "train_start",
            "train_end",
            "best_params",
            "rf_test_acc",
            "rf_bal_acc",
            "rf_mcc",
            "maj_acc_train_rule",
            "prev_day_acc",
            "lr_acc",
            "rf_acc_ci_low",
            "rf_acc_ci_high",
            "dir_p_raw",
            "confusion_matrix",
            "confusion_matrix_labels",
            "permutation_importance",
        }
        required_risk_keys = {
            "har_r2_vs_hist",
            "har_r2_vs_m22",
            "rf_r2_vs_hist",
            "rf_r2_vs_m22",
            "m22_r2_vs_hist",
            "prev_r2_vs_hist",
            "spearman_har",
            "spearman_rf",
            "spearman_m22",
            "dm_har_vs_hist",
            "dm_har_vs_m22",
            "dm_har_vs_rf",
        }

        for item in get_stock_catalog():
            sym = item["symbol"]
            with self.subTest(symbol=sym):
                frozen = load_frozen_stock_results(sym)
                per_stock = frozen["per_stock"]
                self.assertTrue(required_dir_keys.issubset(per_stock["direction"].keys()))
                self.assertTrue(required_risk_keys.issubset(per_stock["risk"].keys()))
                self.assertTrue(bool(frozen["summary_row"]))

    def test_all_pages_render_without_exception(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"Initial render raised exception: {at.exception}")

        for page in PAGES:
            with self.subTest(page=page):
                nav_btn = next((b for b in at.sidebar.button if b.key == f"nav_{page}"), None)
                self.assertIsNotNone(nav_btn, f"Missing sidebar button for {page}")
                nav_btn.click().run()
                self.assertFalse(at.exception, f"Page '{page}' raised exception: {at.exception}")

    def test_market_overview_universe_dropdown_syncs_page(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=60).run()
        jump_sb = next(sb for sb in at.selectbox if sb.key == "mo_jump")
        jump_sb.select("HAYL — Hayleys PLC").run()
        self.assertFalse(at.exception, f"Selecting HAYL raised exception: {at.exception}")
        self.assertEqual(at.session_state["selected_symbol"], "HAYL")
        chart_sb = next(sb for sb in at.selectbox if sb.key == "mo_chart_series")
        self.assertEqual(chart_sb.value, "HAYL — Hayleys PLC")
        all_md = "\n".join(m.value for m in at.markdown)
        self.assertIn("HAYL — Hayleys PLC", all_md)
        self.assertIn("1 / 11", all_md)
        self.assertNotIn(">CFIN<", all_md)

        # Reverse sync: changing chart series while focused on a single stock updates mo_jump
        chart_sb.select("JKH — John Keells Holdings PLC").run()
        self.assertFalse(at.exception, f"Changing chart series to JKH raised exception: {at.exception}")
        self.assertEqual(at.session_state["selected_symbol"], "JKH")
        jump_sb = next(sb for sb in at.selectbox if sb.key == "mo_jump")
        self.assertEqual(jump_sb.value, "JKH — John Keells Holdings PLC")

        # Resetting back to All 11 SL20 Stocks restores full universe table
        jump_sb.select("All 11 SL20 Stocks").run()
        self.assertFalse(at.exception, f"Resetting to All 11 SL20 Stocks raised exception: {at.exception}")
        all_md_reset = "\n".join(m.value for m in at.markdown)
        self.assertIn(">CFIN<", all_md_reset)
        self.assertIn(">HAYL<", all_md_reset)

    def test_market_overview_client_csv_export_button(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=60).run()
        self.assertFalse(at.download_button, "Market Overview should not use server-backed download_button")
        iframes = at.get("iframe")
        self.assertEqual(len(iframes), 1)
        srcdoc = iframes[0].proto.srcdoc
        for token in [
            "text/csv;charset=utf-8;",
            "new Blob",
            'setAttribute("download"',
            "URL.revokeObjectURL",
            "\\uFEFF",
            "sl20_tracked_stock_signals",
            "SYMBOL",
            "COMPANY NAME",
            "CLOSE (LKR)",
            "DAILY CHANGE",
            "PREDICTED DIRECTION",
            "PREDICTED RISK",
            "CONFIDENCE",
            "CFIN",
            "HAYL",
        ]:
            self.assertIn(token, srcdoc)

        # Filtering to HAYL updates exported payload rows to only HAYL
        jump_sb = next(sb for sb in at.selectbox if sb.key == "mo_jump")
        jump_sb.select("HAYL — Hayleys PLC").run()
        filtered_srcdoc = at.get("iframe")[0].proto.srcdoc
        self.assertIn("HAYL", filtered_srcdoc)
        self.assertNotIn('"CFIN"', filtered_srcdoc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
