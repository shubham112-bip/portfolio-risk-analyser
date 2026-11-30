# Project 7: Portfolio Risk Analyser

[![Python 3](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An academic, beginner-friendly **Portfolio Risk Analyser** built for college coursework and viva examinations. The application combines Modern Portfolio Theory (MPT), linear algebra matrix operations, statistical hypothesis testing, and Monte Carlo simulations with Cholesky decomposition in an interactive Streamlit dashboard.

---

## 1. Project Title
**Project 7: Portfolio Risk Analyser**  
*Academic Educational Tool for Portfolio Mathematics & Risk Analysis*

---

## 2. Problem Statement
Investors and finance students often mistakenly assume that portfolio risk is merely the weighted average of individual asset risks. This ignores the critical role of asset covariance and correlation. Furthermore, standard risk models frequently assume normal distributions without verifying whether actual market data exhibits fat tails or skewness. This project provides an accessible, mathematically rigorous computational tool to demonstrate how asset interactions shape portfolio risk and return.

---

## 3. Objectives
- Compute daily percentage returns, mean returns, and standard deviations for 4 to 6 assets.
- Calculate and visualize the Covariance Matrix and Correlation Matrix with an annotated Matplotlib heatmap.
- Implement exact matrix algebra operations for portfolio return ($\mathbf{w}^T \boldsymbol{\mu}$) and portfolio variance ($\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}$).
- Run a 1-year (252 trading days) Monte Carlo simulation ($\ge 10,000$ runs) using **Cholesky decomposition** to preserve joint asset covariances.
- Test historical returns for normality using the **Shapiro-Wilk test** ($\alpha = 0.05$) and explain real-world fat tails.
- Prove mathematically and numerically why diversification reduces portfolio volatility.
- Provide a clean, beginner-friendly Streamlit web interface with interactive metrics and charts.

---

## 4. Features
- **Real NSE Historical Market Data (Default)**: Automatically loads and validates real daily auto-adjusted closing prices for 6 prominent NSE-listed stocks (`RELIANCE`, `HDFCBANK`, `TCS`, `INFY`, `ITC`, `LT`) covering 2,940 actual trading days (from `2015-01-01` to present).
- **Automated Data Pipeline**: Built-in downloader (`scripts/download_nse_data.py`) fetches real market data via `yfinance`, applies auto-adjustments for corporate actions (splits and dividends), and performs automated validation.
- **Flexible Data Input**: Primary default is real market data (`data/real_nse_stock_prices.csv`); also supports custom CSV uploads or fallback demo data.
- **Data Validation & Integrity**: Strictly verifies chronological sorting by Date, checks that prices are strictly positive, and confirms zero missing values.
- **Asset Range**: Supports 4 to 6 stocks or indices.
- **Live Normalization**: Automatically normalizes user-defined portfolio weights to sum to 100%.
- **5 Organized Tabs**:
  1. **Overview**: Executive summary, plain-English portfolio takeaways, normalized price performance chart, and dataset metadata.
  2. **Stock Analysis**: Individual stock returns and volatilities, risk vs. return bar chart, and calculation details.
  3. **Correlation**: Correlation matrix, annotated heatmap, diversification insights, and covariance details.
  4. **Risk Simulation**: 1-year Monte Carlo simulation using Cholesky decomposition, return distribution histogram, loss probabilities, Monte Carlo 95% VaR, and Shapiro-Wilk test.
  5. **Diversification**: Numerical comparison of weighted individual volatility vs. Annual Portfolio Volatility, risk reduction metric, and viva quick reference.

---

## 5. Technologies Used
- **Python 3**: Core programming language.
- **Pandas**: Tabular data manipulation and CSV parsing.
- **NumPy**: Linear algebra, vector dot products, and random number generation.
- **Matplotlib**: Correlation heatmaps, normality Q-Q plots, and Monte Carlo histograms.
- **SciPy (`scipy.stats`)**: Statistical distributions, probability fitting, and Shapiro-Wilk normality tests.
- **Streamlit**: Interactive web dashboard and UI metric cards.
- **yfinance**: Automated downloader for real NSE historical market data.

---

## 6. Folder Structure
```text
mathsMiniProject/
│
├── app.py                         # Main Streamlit web application
├── requirements.txt               # Python package dependencies
├── sample_prices.csv              # Fallback synthetic demo dataset
├── README.md                      # Comprehensive project documentation
│
├── scripts/
│   └── download_nse_data.py       # Automated real market data downloader & validator
│
├── data/
│   ├── README.md                  # Dataset requirements and CSV guidelines
│   ├── real_nse_stock_prices.csv  # Primary default real NSE historical dataset (2015-present)
│   ├── real_nse_stock_prices_backup.csv # Verified original dataset backup (SHA-256: 805e98e1...)
│   └── raw/                       # Individual raw OHLCV datasets for the 6 NSE stocks
│
└── report/
    └── REPORT_STRUCTURE.md        # Detailed academic project report structure
```

---

## 7. Installation Steps

### Step 1: Clone or navigate to the repository
```bash
cd /Users/shubham/Documents/mathsMiniProject
```

### Step 2: Create a virtual environment
```bash
python3 -m venv .venv
```

### Step 3: Activate the virtual environment
- **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```
- **Windows (Command Prompt)**:
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **Windows (PowerShell)**:
  ```powershell
  .venv\Scripts\Activate.ps1
  ```

### Step 4: Install dependencies
```bash
pip install -r requirements.txt
```

---

## 8. How to Run the Project
With the virtual environment activated, run:
```bash
streamlit run app.py
```
Streamlit will automatically launch the dashboard in your default browser at `http://localhost:8501`.

---

## 9. Real NSE Market Data Pipeline
To download or refresh real historical market data from the National Stock Exchange of India (NSE) via Yahoo Finance:

```bash
# Full download from 2015-01-01 to present
python scripts/download_nse_data.py

# Or incremental update (fetches newly completed trading sessions)
python scripts/download_nse_data.py --update
```

### Data Pipeline Details:
- **Tickers:** `RELIANCE.NS`, `HDFCBANK.NS`, `TCS.NS`, `INFY.NS`, `ITC.NS`, `LT.NS` (saved without `.NS` suffix).
- **Date Range:** `2015-01-01` to current trading date (~2,940 trading sessions).
- **Frequency:** Daily (`1d`).
- **Price Field:** **Auto-adjusted Close** (`auto_adjust=True`), which accounts for stock splits, dividends, and corporate actions.
- **Validation:** Strict verification ensuring zero missing values, zero duplicates, positive prices, finite returns, and positive semi-definite covariance (Cholesky ready).
- **Target Location:** `data/real_nse_stock_prices.csv`.
- **Backup Location:** `data/real_nse_stock_prices_backup.csv` (preserving original dataset with SHA-256 `805e98e14d8234df847f9ba0582f456dd43207c9ee72a2b7d56823fb95715b53`).

---

## 10. CSV Format
If uploading your own dataset, format your CSV file as follows:
- The first column must be a `Date` column (e.g. `YYYY-MM-DD`).
- Include between **4 and 6 numeric columns** representing closing prices.
- Ensure prices are positive numbers without empty rows.

Example:
```csv
Date,Stock_A,Stock_B,Stock_C,Stock_D,Stock_E,Stock_F
2026-01-01,100.00,105.00,98.00,120.00,110.00,95.00
2026-01-02,101.20,104.50,98.80,121.10,109.40,96.10
2026-01-03,100.80,106.10,100.20,119.50,111.20,95.70
```

---

## 11. Mathematical Formulas

### 1. Daily Returns
$$\text{daily\_return}_t = \frac{\text{Price}_t - \text{Price}_{t-1}}{\text{Price}_{t-1}}$$

### 2. Portfolio Expected Return
$$\mathbb{E}[R_p] = \mathbf{w}^T \boldsymbol{\mu} = \sum_{i=1}^n w_i \mu_i$$

### 3. Portfolio Variance
$$\sigma_p^2 = \mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w} = \sum_{i=1}^n \sum_{j=1}^n w_i w_j \sigma_{ij}$$

### 4. Portfolio Volatility (Standard Deviation)
$$\sigma_p = \sqrt{\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}}$$

### 5. Annualisation (252 Trading Days)
$$\text{Annualised Return} = \mathbb{E}[R_p] \times 252$$
$$\text{Annualised Volatility} = \sigma_p \times \sqrt{252}$$

---

## 11. Monte Carlo Methodology
1. **Horizon**: 1 year = 252 trading days.
2. **Preserving Covariance**: Decompose the daily covariance matrix using **Cholesky decomposition**:
   $$\boldsymbol{\Sigma} = \mathbf{L} \mathbf{L}^T$$
3. **Correlated Returns**: Generate independent standard normal random variables $\mathbf{Z}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and compute:
   $$\mathbf{R}_t = \boldsymbol{\mu} + \mathbf{L} \mathbf{Z}_t$$
4. **Daily Portfolio Return**: $r_{p,t} = \mathbf{w}^T \mathbf{R}_t$.
5. **Compounding**: For each simulation path $s \in \{1, \dots, S\}$:
   $$R_{p,\text{annual}}^{(s)} = \prod_{t=1}^{252} (1 + r_{p,t}^{(s)}) - 1$$
6. **Loss Probability**:
   $$P(\text{Loss} > \theta) = \frac{1}{S} \sum_{s=1}^S \mathbb{I}(R_{p,\text{annual}}^{(s)} \le -\theta)$$

---

## 12. Normality Test (Shapiro-Wilk)
- Evaluates whether daily historical returns follow a Gaussian distribution.
- **Null Hypothesis ($H_0$)**: Returns are normally distributed.
- **Significance Level**: $\alpha = 0.05$.
- If $p < 0.05$: Reject $H_0$. Portfolio returns exhibit statistically significant non-normality.
- **Financial Note**: Real financial returns frequently display excess kurtosis (**fat tails**) and skewness. The Normal distribution is an educational baseline, not a guaranteed reality.

---

## 13. Diversification Explanation
Portfolio variance expands into:
$$\text{Var}(R_p) = \sum_{i=1}^n w_i^2 \sigma_i^2 + 2 \sum_{i < j} w_i w_j \rho_{ij} \sigma_i \sigma_j$$
When correlations are below $+1$ ($\rho_{ij} < 1$), the covariance terms are smaller than the product of individual standard deviations. As a result:
$$\sigma_p < \sum_{i=1}^n w_i \sigma_i$$
The app computes the **Risk Reduction (Diversification Benefit)** in Tab 5:
$$\text{Risk Reduction} = \left(\sum_{i=1}^n w_i \sigma_{i,\text{annual}}\right) - \sigma_{p,\text{annual}}$$

---

## 14. Viva Questions and Answers

### Q1: What does the matrix operation `w.T @ Sigma @ w` compute?
**Answer**: It computes the scalar portfolio variance $\sigma_p^2$. The row vector $\mathbf{w}^T$ ($1 \times n$) is multiplied by the covariance matrix $\boldsymbol{\Sigma}$ ($n \times n$), yielding an intermediate vector ($1 \times n$) that is then multiplied by the column vector $\mathbf{w}$ ($n \times 1$), resulting in a single scalar number.

### Q2: Why is Cholesky decomposition used in the Monte Carlo simulation?
**Answer**: Standard random number generators only produce independent (uncorrelated) standard normal variables. Stocks in the real market are correlated. Cholesky decomposition factors $\boldsymbol{\Sigma} = \mathbf{L} \mathbf{L}^T$. Multiplying independent shocks $\mathbf{Z}$ by $\mathbf{L}$ restores the exact empirical covariance structure: $\text{Cov}(\mathbf{L} \mathbf{Z}) = \mathbf{L} \mathbf{I} \mathbf{L}^T = \boldsymbol{\Sigma}$.

### Q3: Why do we annualise return by 252 and volatility by $\sqrt{252}$?
**Answer**: There are 252 trading days in a typical financial year. Returns compound linearly with time ($252 \times \mu$), and variances also scale linearly with time ($252 \times \sigma^2$). Because standard deviation is the square root of variance, volatility scales with the square root of time: $\sqrt{252} \times \sigma$.

### Q4: What does a Shapiro-Wilk p-value $< 0.05$ indicate?
**Answer**: It means we reject the null hypothesis at the 5% significance level. The returns do not strictly follow a Gaussian distribution, typically due to fat tails (kurtosis) or market shocks.

### Q5: How does diversification reduce risk without reducing expected return?
**Answer**: Portfolio return is a linear combination of asset returns ($\sum w_i \mu_i$), but portfolio variance depends on pairwise covariances ($2 \sum w_i w_j \rho_{ij} \sigma_i \sigma_j$). When $\rho_{ij} < 1$, asset movements partially cancel each other out, lowering $\sigma_p$ while expected return remains unchanged.

---

## 15. Limitations
1. **Historical Bias**: Assumes historical mean returns and covariance will persist over the future simulation horizon.
2. **Constant Volatility**: Does not model time-varying volatility clustering (e.g., GARCH effects).
3. **Rebalancing**: Assumes static weights without transaction costs or slippage.
4. **Educational Tool**: Designed strictly for academic demonstrations and not as commercial investment advice.
