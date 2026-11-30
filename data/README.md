# Dataset Directory

This directory contains information about the price datasets used in the **Portfolio Risk Analyser** application.

## CSV File Requirements

To analyse your own portfolio, upload a CSV file with the following specifications:

1. **Date Column**:
   - The first column should be named `Date` (e.g., `YYYY-MM-DD`).
   - If not named `Date`, the first column will be treated as the timestamp index.

2. **Asset Columns**:
   - Between **4 and 6 numeric asset columns** representing daily closing prices.
   - Example columns: `Stock_A, Stock_B, Stock_C, Stock_D, Stock_E, Stock_F` or real tickers like `AAPL, MSFT, GOOGL, AMZN, JNJ`.

3. **Data Rows**:
   - At least 30 trading days of historical data are recommended; ideally 252 trading days (1 full trading year).
   - Prices should be positive floating-point numbers or integers.
   - Missing values should be minimal (the app will drop rows with missing values).

## Example CSV Format

```csv
Date,Stock_A,Stock_B,Stock_C,Stock_D,Stock_E,Stock_F
2026-01-01,100.00,105.00,98.00,120.00,110.00,95.00
2026-01-02,101.20,104.50,98.80,121.10,109.40,96.10
2026-01-03,100.80,106.10,100.20,119.50,111.20,95.70
...
```

## Primary Default Dataset: Real NSE Historical Market Data

The primary dataset used by the application is:
`data/real_nse_stock_prices.csv`

### Dataset Specifications:
- **Source**: Yahoo Finance Historical Market Data for the National Stock Exchange of India (NSE) via `yfinance`.
- **Stocks Included (6 Indian Equities)**:
  1. `RELIANCE` (Reliance Industries Ltd. - Energy & Conglomerate)
  2. `HDFCBANK` (HDFC Bank Ltd. - Banking & Financials)
  3. `TCS` (Tata Consultancy Services Ltd. - IT Services)
  4. `INFY` (Infosys Ltd. - IT Services)
  5. `ITC` (ITC Ltd. - FMCG & Consumer Goods)
  6. `LT` (Larsen & Toubro Ltd. - Infrastructure & Engineering)
- **Date Range**: `2015-01-01` to current date (`2026-11-30`).
- **Total Trading Days**: 2,940 actual NSE trading sessions (2,939 daily return observations).
- **Price Field**: Auto-adjusted Daily Close (`auto_adjust=True`), which accounts for all historical stock splits, dividends, and corporate actions to prevent discontinuous returns.
- **Data Quality**: 100% complete, zero missing values, zero duplicates, strictly positive prices, and positive semi-definite covariance (Cholesky ready).

### Automated Pipeline:
To refresh or update the dataset:
```bash
python scripts/download_nse_data.py
# Or incremental update:
python scripts/download_nse_data.py --update
```

### Original Dataset Backup:
The original 247-day dataset is preserved in:
`data/real_nse_stock_prices_backup.csv`
- **SHA-256**: `805e98e14d8234df847f9ba0582f456dd43207c9ee72a2b7d56823fb95715b53`
- **Trading Sessions**: 247

Raw individual OHLCV CSVs are preserved in `data/raw/`:
- `data/raw/RELIANCE_raw_daily.csv`
- `data/raw/HDFCBANK_raw_daily.csv`
- `data/raw/TCS_raw_daily.csv`
- `data/raw/INFY_raw_daily.csv`
- `data/raw/ITC_raw_daily.csv`
- `data/raw/LT_raw_daily.csv`

## Fallback Sample Data

A pre-generated fallback file named `sample_prices.csv` is provided in the project root directory for offline viva demonstrations.
