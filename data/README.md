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
- **Source**: Yahoo Finance Historical Market Data for the National Stock Exchange of India (NSE).
- **Stocks Included (6 Indian Equities)**:
  1. `RELIANCE` (Reliance Industries Ltd. - Energy & Conglomerate)
  2. `HDFCBANK` (HDFC Bank Ltd. - Banking & Financials)
  3. `TCS` (Tata Consultancy Services Ltd. - IT Services)
  4. `INFY` (Infosys Ltd. - IT Services)
  5. `ITC` (ITC Ltd. - FMCG & Consumer Goods)
  6. `LT` (Larsen & Toubro Ltd. - Infrastructure & Engineering)
- **Date Range**: `2025-11-27` to `2026-11-27`
- **Total Trading Days**: 247 actual NSE trading sessions.
- **Price Field**: Daily Closing Price in INR (`Close`).
- **Data Quality**: 100% complete, zero missing values, strictly sorted chronologically.

Raw individual OHLCV CSVs are preserved in `data/raw/`:
- `data/raw/RELIANCE_raw_daily.csv`
- `data/raw/HDFCBANK_raw_daily.csv`
- `data/raw/TCS_raw_daily.csv`
- `data/raw/INFY_raw_daily.csv`
- `data/raw/ITC_raw_daily.csv`
- `data/raw/LT_raw_daily.csv`

## Fallback Sample Data

A pre-generated fallback file named `sample_prices.csv` is provided in the project root directory for offline viva demonstrations.
