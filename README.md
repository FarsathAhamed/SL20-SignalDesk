# CSE SL20 Analytics — ML Forecast & Risk Dashboard

An interactive **Python + Streamlit + Plotly** dashboard for Colombo Stock Exchange (**S&P SL20**) historical analysis, next-day Random Forest direction signals (`UP` / `NOT-UP`), and HAR intraday volatility risk forecasts (`(High - Low) / Close`), built on the leakage-controlled CSE S&P SL20 pipeline.

## Covered Equities (11 S&P SL20 Constituents)

`CFIN`, `COMB`, `DIAL`, `HAYL`, `HHL`, `HNB`, `JKH`, `LOLC`, `NDB`, `SAMP`, `VONE`

## Run Locally (PyCharm / Terminal)

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Launch Streamlit dashboard
streamlit run app/streamlit_app.py
```

## Run Smoke Tests

```bash
python -m unittest tests/test_app_smoke.py
```

## Project Structure

```text
cse-sl20-forecast-dashboard/
├── .streamlit/
│   └── config.toml
├── app/
│   ├── predictor.py
│   ├── charts.py
│   └── streamlit_app.py
├── configs/
│   └── protocol.yaml
├── data/
│   ├── raw_cse/
│   └── processed/
├── results/
│   ├── summary_11_stocks.csv
│   └── per_stock/
├── src/
│   ├── fetch_cse_data.py
│   ├── audit_data.py
│   ├── cleaning.py
│   ├── features.py
│   ├── split.py
│   ├── models_direction.py
│   ├── models_risk.py
│   ├── run_all_stocks.py
│   ├── summarize_results.py
│   └── make_figures.py
├── tests/
│   └── test_app_smoke.py
├── requirements.txt
└── README.md
```
