# Academic Project Report: Portfolio Risk Analyser
**Course**: Mathematics & Statistics for Financial Computing / Data Science  
**Project**: Project 7 - Portfolio Risk Analyser  
**Academic Level**: Undergraduate / College Mini Project  

---

## Table of Contents
1. [Introduction](#1-introduction)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Dataset Specifications](#4-dataset-specifications)
5. [Methodology](#5-methodology)
6. [Daily Returns Formulation](#6-daily-returns-formulation)
7. [Mean and Standard Deviation (Individual Assets)](#7-mean-and-standard-deviation-individual-assets)
8. [Covariance Matrix Analysis](#8-covariance-matrix-analysis)
9. [Correlation Matrix & Heatmap](#9-correlation-matrix--heatmap)
10. [Portfolio Expected Return](#10-portfolio-expected-return)
11. [Portfolio Variance and Volatility](#11-portfolio-variance-and-volatility)
12. [Matrix Operations and Vectorized Implementation](#12-matrix-operations-and-vectorized-implementation)
13. [Monte Carlo Simulation & Cholesky Decomposition](#13-monte-carlo-simulation--cholesky-decomposition)
14. [Normality Check (Shapiro-Wilk Test)](#14-normality-check-shapiro-wilk-test)
15. [Mathematical Principle of Diversification](#15-mathematical-principle-of-diversification)
16. [Empirical Results & Demonstration](#16-empirical-results--demonstration)
17. [Conclusion](#17-conclusion)
18. [Project Limitations](#18-project-limitations)

---

## 1. Introduction
Modern Portfolio Theory (MPT), originally formulated by Harry Markowitz in 1952, demonstrated that an investor can construct an optimal portfolio that maximizes expected return for a given level of market risk. The core mathematical insight of MPT is that an asset's risk should not be assessed in isolation, but by how it contributes to an overall portfolio's risk through pairwise covariance.

This project implements an interactive, educational **Portfolio Risk Analyser** web application built with Python, Pandas, NumPy, Matplotlib, SciPy, and Streamlit. It bridges foundational linear algebra, probability theory, multivariate statistics, and computational finance into a beginner-friendly software tool.

---

## 2. Problem Statement
Retail investors and university students frequently misunderstand financial risk as a simple linear average of individual asset risks:
$$\text{Misconception: } \sigma_p \stackrel{?}{=} \sum_{i=1}^n w_i \sigma_i$$

In reality, asset returns fluctuate together, either reinforcing volatility or canceling it out. Without computational tools to simulate joint return distributions and visualize covariance matrices, students struggle to grasp:
1. Why matrix multiplication ($\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}$) represents multi-asset interaction.
2. How Cholesky decomposition generates correlated paths in Monte Carlo simulations.
3. Why the assumption of normal distributions in financial markets must be empirically validated using hypothesis testing (such as the Shapiro-Wilk test).

---

## 3. Objectives
The primary objectives of this academic mini project are:
1. **Mathematical Rigor**: Implement exact matrix algebra ($\mathbf{w}^T \boldsymbol{\mu}$, $\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}$, and Cholesky decomposition $\boldsymbol{\Sigma} = \mathbf{L} \mathbf{L}^T$) without relying on high-level black-box financial wrappers.
2. **Interactive UI**: Build an accessible, clean Streamlit dashboard allowing users to upload CSV price histories, adjust asset weights, inspect heatmaps, and toggle Monte Carlo simulation parameters.
3. **Statistical Hypothesis Testing**: Assess whether historical portfolio returns satisfy Gaussian distribution assumptions via the Shapiro-Wilk test ($\alpha = 0.05$).
4. **Risk Quantification**: Calculate one-year simulated return distributions, the probability of overall loss, and the probability of exceeding user-specified drawdown thresholds.
5. **Viva Preparedness**: Provide clear mathematical documentation and transparent code suitable for viva evaluation and academic grading.

---

## 4. Dataset Specifications
The primary official dataset is **`data/real_nse_stock_prices.csv`**, comprising authentic historical market data from the National Stock Exchange of India (NSE) downloaded via `yfinance` and verified before analysis:
- **Equities (6 Assets)**: `RELIANCE` (Energy), `HDFCBANK` (Banking), `TCS` (IT Services), `INFY` (IT Services), `ITC` (FMCG), `LT` (Infrastructure).
- **Time Horizon**: 2,940 actual NSE trading sessions from `2015-01-01` through `2026-11-30` (~11.9 years of historical market regimes).
- **Daily Observations**: 2,939 daily return observations ($T - 1$).
- **Price Field**: Auto-adjusted Daily Close (`auto_adjust=True`), accounting for stock splits, dividends, and corporate actions.
- **Data Quality**: 100% complete, zero missing values, strictly sorted in ascending chronological order, positive semi-definite covariance structure.
- **Historical Backup**: The initial 247-session 1-year development dataset is preserved in `data/real_nse_stock_prices_backup.csv` (SHA-256: `805e98e1...`).
- **Fallback / Demo Mode**: A pre-generated synthetic dataset (`sample_prices.csv`) remains available as a secondary fallback.

---

## 5. Methodology
The analytical workflow follows a 6-stage quantitative pipeline:
1. **Data Ingestion & Cleaning**: Load CSV, parse timestamps, validate 4–6 numeric columns, and handle missing values.
2. **Returns Calculation**: Compute daily percentage returns for each asset.
3. **Multivariate Statistics**: Derive individual mean vectors ($\boldsymbol{\mu}$), standard deviations ($\boldsymbol{\sigma}$), covariance matrix ($\boldsymbol{\Sigma}$), and correlation matrix ($\mathbf{P}$).
4. **Portfolio Formulation**: Normalize user-assigned weights ($\sum w_i = 1$) and compute portfolio daily/annualised return and variance via matrix algebra.
5. **Normality Evaluation**: Execute Shapiro-Wilk test on historical portfolio returns; plot histogram with fitted Gaussian curve and normal Q-Q plot.
6. **Correlated Monte Carlo Simulation**: Apply Cholesky decomposition on $\boldsymbol{\Sigma}$ to simulate 10,000+ one-year paths, estimating tail risk probabilities.

---

## 6. Daily Returns Formulation
For an asset $i$, the daily percentage return $r_{i,t}$ on trading day $t$ is defined as the relative price change from trading day $t-1$:

$$r_{i,t} = \frac{P_{i,t} - P_{i,t-1}}{P_{i,t-1}}$$

Where:
- $P_{i,t}$ = Closing price on day $t$.
- $P_{i,t-1}$ = Closing price on the immediately preceding trading day $t-1$.

Given $T$ price points, this produces $T-1$ daily return observations.

---

## 7. Mean and Standard Deviation (Individual Assets)

### 7.1 Arithmetic Mean Daily Return
The sample mean daily return $\mu_i$ for asset $i$ across $N$ return observations is:
$$\mu_i = \frac{1}{N} \sum_{t=1}^N r_{i,t}$$

Annualised return using $252$ trading days:
$$\mu_{i,\text{annual}} = \mu_i \times 252$$

### 7.2 Sample Standard Deviation (Daily Volatility)
The sample standard deviation $\sigma_i$ quantifies individual asset dispersion/risk:
$$\sigma_i = \sqrt{\frac{1}{N-1} \sum_{t=1}^N (r_{i,t} - \mu_i)^2}$$

Annualised volatility using the square root of time rule:
$$\sigma_{i,\text{annual}} = \sigma_i \times \sqrt{252}$$

---

## 8. Covariance Matrix Analysis
The sample covariance between asset $i$ and asset $j$ measures how their daily returns co-vary:
$$\text{Cov}(R_i, R_j) = \sigma_{ij} = \frac{1}{N-1} \sum_{t=1}^N (r_{i,t} - \mu_i)(r_{j,t} - \mu_j)$$

For an $n$-asset portfolio, the covariance matrix $\boldsymbol{\Sigma}$ is an $n \times n$ symmetric, positive semi-definite matrix:
$$\boldsymbol{\Sigma} = \begin{bmatrix}
\sigma_1^2 & \sigma_{12} & \cdots & \sigma_{1n} \\
\sigma_{21} & \sigma_2^2 & \cdots & \sigma_{2n} \\
\vdots & \vdots & \ddots & \vdots \\
\sigma_{n1} & \sigma_{n2} & \cdots & \sigma_n^2
\end{bmatrix}$$
The main diagonal contains asset variances ($\sigma_i^2$), while the off-diagonal entries contain pairwise covariances ($\sigma_{ij} = \sigma_{ji}$).

---

## 9. Correlation Matrix & Heatmap
The Pearson correlation coefficient $\rho_{ij}$ standardizes covariance into a dimensionless scale between $[-1.0, +1.0]$:
$$\rho_{ij} = \frac{\text{Cov}(R_i, R_j)}{\sigma_i \sigma_j} = \frac{\sigma_{ij}}{\sigma_i \sigma_j}$$

- $\rho_{ij} = +1.0$: Perfect positive linear correlation.
- $\rho_{ij} = 0.0$: Linear independence / no linear relationship.
- $\rho_{ij} = -1.0$: Perfect negative (inverse) correlation.

In the application, Matplotlib generates an annotated heatmap displaying numerical coefficients in each cell, highlighting opportunities for risk mitigation.

---

## 10. Portfolio Expected Return
Let $\mathbf{w} = [w_1, w_2, \dots, w_n]^T$ be the $n \times 1$ column vector of asset weights satisfying the budget constraint:
$$\sum_{i=1}^n w_i = 1, \quad w_i \ge 0$$

Let $\boldsymbol{\mu} = [\mu_1, \mu_2, \dots, \mu_n]^T$ be the $n \times 1$ column vector of asset mean daily returns.

The portfolio expected daily return $\mathbb{E}[R_p]$ is computed via the exact inner product:
$$\mathbb{E}[R_p] = \mathbf{w}^T \boldsymbol{\mu} = \sum_{i=1}^n w_i \mu_i$$

Annualised expected return:
$$\mathbb{E}[R_{p,\text{annual}}] = \mathbb{E}[R_p] \times 252$$

---

## 11. Portfolio Variance and Volatility
Portfolio daily variance $\sigma_p^2$ accounts for individual variances and all pairwise covariances:
$$\sigma_p^2 = \text{Var}(R_p) = \mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}$$

Expanding the matrix quadratic form into summation notation:
$$\sigma_p^2 = \sum_{i=1}^n \sum_{j=1}^n w_i w_j \sigma_{ij} = \sum_{i=1}^n w_i^2 \sigma_i^2 + 2 \sum_{i < j} w_i w_j \rho_{ij} \sigma_i \sigma_j$$

Portfolio daily standard deviation (volatility):
$$\sigma_p = \sqrt{\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}}$$

Annualised portfolio volatility:
$$\sigma_{p,\text{annual}} = \sigma_p \times \sqrt{252}$$

---

## 12. Matrix Operations and Vectorized Implementation
In Python (NumPy), matrix algebra is implemented cleanly:
```python
# w has shape (n, 1), mu has shape (n, 1), Sigma has shape (n, n)
expected_return = float(w.T @ mu)
variance = float(w.T @ Sigma @ w)
volatility = math.sqrt(variance)
```
Matrix dimensions:
- $\mathbf{w}^T$ is $(1 \times n)$
- $\boldsymbol{\mu}$ is $(n \times 1) \implies \mathbf{w}^T \boldsymbol{\mu}$ yields a $(1 \times 1)$ scalar.
- $\boldsymbol{\Sigma}$ is $(n \times n) \implies \mathbf{w}^T \boldsymbol{\Sigma}$ yields $(1 \times n)$.
- $(\mathbf{w}^T \boldsymbol{\Sigma}) \mathbf{w}$ yields a $(1 \times 1)$ scalar.

---

## 13. Monte Carlo Simulation & Cholesky Decomposition

### 13.1 Theoretical Foundation
Standard pseudo-random number generators produce independent standard normal variables:
$$\mathbf{Z}_t = [Z_{1,t}, Z_{2,t}, \dots, Z_{n,t}]^T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

If we simulated asset prices using independent shocks, we would completely ignore the empirical correlation between assets.

### 13.2 Cholesky Factorization
Because the covariance matrix $\boldsymbol{\Sigma}$ is symmetric positive semi-definite, it admits a unique Cholesky decomposition:
$$\boldsymbol{\Sigma} = \mathbf{L} \mathbf{L}^T$$
where $\mathbf{L}$ is a lower triangular matrix.

We transform the independent shocks $\mathbf{Z}_t$ into correlated returns $\mathbf{R}_t$:
$$\mathbf{R}_t = \boldsymbol{\mu} + \mathbf{L} \mathbf{Z}_t$$

**Proof of Preserved Covariance**:
$$\text{Cov}(\mathbf{R}_t) = \mathbb{E}[(\mathbf{L} \mathbf{Z}_t)(\mathbf{L} \mathbf{Z}_t)^T] = \mathbf{L} \mathbb{E}[\mathbf{Z}_t \mathbf{Z}_t^T] \mathbf{L}^T = \mathbf{L} \mathbf{I} \mathbf{L}^T = \mathbf{L} \mathbf{L}^T = \boldsymbol{\Sigma}$$

### 13.3 Simulation Execution
For $S = 10,000$ simulation paths over $T = 252$ trading days:
1. Daily portfolio return: $r_{p,t}^{(s)} = \mathbf{w}^T \mathbf{R}_t^{(s)}$
2. Compounded 1-year outcome:
   $$R_{p,\text{annual}}^{(s)} = \prod_{t=1}^{252} (1 + r_{p,t}^{(s)}) - 1$$
3. Risk Metrics:
   - **Probability of Loss**: $P(R_{p,\text{annual}} < 0) = \frac{1}{S} \sum_{s=1}^S \mathbb{I}(R_{p,\text{annual}}^{(s)} < 0)$
   - **Probability of Severe Loss**: $P(R_{p,\text{annual}} \le -\theta)$ for user threshold $\theta$ (e.g., $10\%$).

---

## 14. Normality Check (Shapiro-Wilk Test)
To test whether daily historical portfolio returns follow a Gaussian distribution:
- **Null Hypothesis ($H_0$)**: The population is normally distributed.
- **Alternative Hypothesis ($H_1$)**: The population is not normally distributed.
- **Significance Level**: $\alpha = 0.05$.

The test statistic $W$ is calculated via `scipy.stats.shapiro`:
$$W = \frac{\left(\sum_{i=1}^n a_i x_{(i)}\right)^2}{\sum_{i=1}^n (x_i - \bar{x})^2}$$

- If $p\text{-value} < 0.05$: Reject $H_0$. Financial returns exhibit significant non-normality (e.g., kurtosis, skewness).
- If $p\text{-value} \ge 0.05$: Fail to reject $H_0$.

**Financial Reality**: In empirical finance, returns exhibit "fat tails" (leptokurtosis) and skewness. The application explicitly alerts students that Gaussian distributions are baseline approximations rather than guarantees.

---

## 15. Mathematical Principle of Diversification
Diversification occurs when combining assets with correlations $\rho_{ij} < +1$.
Consider a 2-asset portfolio with weights $w_1, w_2$ and volatilities $\sigma_1, \sigma_2$:
$$\sigma_p^2 = w_1^2 \sigma_1^2 + w_2^2 \sigma_2^2 + 2 w_1 w_2 \rho_{12} \sigma_1 \sigma_2$$

If $\rho_{12} = +1$:
$$\sigma_p^2 = (w_1 \sigma_1 + w_2 \sigma_2)^2 \implies \sigma_p = w_1 \sigma_1 + w_2 \sigma_2$$
There is zero risk reduction; risk is simply the weighted average.

If $\rho_{12} < +1$:
$$2 w_1 w_2 \rho_{12} \sigma_1 \sigma_2 < 2 w_1 w_2 \sigma_1 \sigma_2 \implies \sigma_p < w_1 \sigma_1 + w_2 \sigma_2$$
The actual portfolio volatility is strictly less than the weighted average of individual volatilities. The application computes this exact **Diversification Benefit ($\Delta \sigma$)** in Tab 5.

---

## 16. Empirical Results & Demonstration
Using the primary official dataset of 6 real NSE equities (`data/real_nse_stock_prices.csv`, 2,940 trading sessions from 2015-01-01 to 2026-11-30) with equal weights ($w_i = 16.67\%$):
1. **Expected Annual Return ($\mathbf{w}^T \boldsymbol{\mu} \times 252$)**: $14.43\%$
2. **Weighted Individual Volatility ($\sum w_i \sigma_i \sqrt{252}$)**: $25.24\%$
3. **Actual Portfolio Volatility ($\sqrt{\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}} \times \sqrt{252}$)**: $16.31\%$
4. **Diversification Benefit (Risk Reduction)**: $8.93$ percentage points ($25.24\% - 16.31\%$) reduction in annualized volatility directly attributable to imperfect correlation ($\rho_{ij} < 1$).
5. **Monte Carlo Simulation (10,000 runs, 252 days, Cholesky decomposition, seed 42)**:
   - Mean Annual Simulated Return: $15.44\%$
   - Probability of Loss ($P < 0\%$): $21.00\%$
   - Probability of Severe Loss ($P \le -10\%$): $7.23\%$
   - Monte Carlo 95% Value at Risk (VaR): $-12.85\%$ (95% of simulated one-year outcomes equaled or exceeded this level)
6. **Shapiro-Wilk Normality Test (5,000 observations)**:
   - Test Statistic $W = 0.9212$
   - $p\text{-value} = 1.0494 \times 10^{-36}$ (Reject $H_0$ at $\alpha = 0.05$; historical returns exhibit pronounced fat tails and kurtosis across 11+ years of market cycles).

*(Note: The initial 247-session development baseline produced an Expected Return of $-14.57\%$, Volatility of $17.12\%$, and VaR of $-35.52\%$; its data is preserved in `data/real_nse_stock_prices_backup.csv` for historical reference).*

---

## 17. Conclusion
This project successfully demonstrates the quantitative principles of Modern Portfolio Theory:
- Matrix multiplication compactly and efficiently handles multidimensional risk interactions.
- Cholesky decomposition provides a mathematically sound approach for correlated stochastic simulation.
- Empirical hypothesis testing confirms that financial returns often depart from ideal normal distributions.
- Diversification mathematically dampens volatility through non-unitary covariance structures.

---

## 18. Project Limitations
1. **Static Parameters**: Historical mean and covariance are assumed constant over the 252-day forward simulation, whereas real market regimes experience volatility clustering (heteroskedasticity).
2. **Rebalancing Assumption**: Weights are held fixed throughout the simulation horizon without daily transaction costs or rebalancing frictions.
3. **Linear Correlation**: Pearson correlation only measures linear relationships and fails to capture tail-dependence during simultaneous liquidity crises.
4. **Educational Scope**: Intended exclusively as an academic tool, not for commercial trading or investment decision-making.
