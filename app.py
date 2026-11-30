
"""
Portfolio Risk Analyser - Academic Mini Project
-----------------------------------------------
Tech Stack: Python, Pandas, NumPy, Matplotlib, SciPy, Streamlit.
Designed for college viva demonstrations with clean, modular, and beginner-friendly code.
"""

import math
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import streamlit as st

# Set Streamlit page configuration
st.set_page_config(
    page_title="Portfolio Risk Analyser",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# 1. HELPER & CALCULATION FUNCTIONS
# -----------------------------------------------------------------------------

def generate_sample_dataset(n_days: int = 252, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic closing prices for 6 sample assets over 252 trading days.
    Clearly labeled as educational/demo data.
    """
    np.random.seed(seed)
    assets = ['Stock_A', 'Stock_B', 'Stock_C', 'Stock_D', 'Stock_E', 'Stock_F']
    
    # Generate business dates (Monday to Friday)
    start_date = datetime(2025, 1, 1)
    dates = []
    curr = start_date
    while len(dates) < n_days:
        if curr.weekday() < 5:
            dates.append(curr.strftime('%Y-%m-%d'))
        curr += timedelta(days=1)
        
    # Correlation structure representing diverse market sectors:
    # A & B: Tech (correlated ~0.72)
    # C: Defensive/Utility (low corr ~0.25)
    # D: Growth (volatile ~0.65 with tech)
    # E: Bond/Hedge (negative/near zero corr ~ -0.22)
    # F: Consumer Staples (moderate corr ~0.45)
    corr_matrix = np.array([
        [1.00,  0.72,  0.25,  0.65, -0.22,  0.45],
        [0.72,  1.00,  0.30,  0.58, -0.18,  0.40],
        [0.25,  0.30,  1.00,  0.15,  0.10,  0.55],
        [0.65,  0.58,  0.15,  1.00, -0.30,  0.35],
        [-0.22, -0.18, 0.10, -0.30,  1.00,  0.05],
        [0.45,  0.40,  0.55,  0.35,  0.05,  1.00]
    ])
    
    # Ensure matrix is symmetric positive semi-definite
    eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
    eigenvalues[eigenvalues < 1e-8] = 1e-8
    corr_matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(corr_matrix)))
    corr_matrix = inv_sqrt @ corr_matrix @ inv_sqrt

    # Annual volatilities and daily volatilities (assuming 252 days)
    annual_vols = np.array([0.20, 0.22, 0.12, 0.28, 0.08, 0.16])
    daily_vols = annual_vols / np.sqrt(252)
    cov_matrix = np.outer(daily_vols, daily_vols) * corr_matrix

    # Annual mean returns and daily mean returns
    annual_means = np.array([0.11, 0.13, 0.05, 0.15, 0.03, 0.08])
    daily_means = annual_means / 252

    # Cholesky decomposition for correlated daily returns
    cholesky_l = np.linalg.cholesky(cov_matrix)
    raw_shocks = np.random.normal(0, 1, size=(n_days, len(assets)))
    # Standardize sample shocks so sample drift matches realistic academic targets
    shocks = (raw_shocks - raw_shocks.mean(axis=0)) / raw_shocks.std(axis=0)
    simulated_returns = daily_means + (shocks @ cholesky_l.T)

    # Convert returns into price series starting at base prices
    base_prices = np.array([100.0, 105.0, 98.0, 120.0, 110.0, 95.0])
    prices = np.zeros((n_days, len(assets)))
    prices[0] = base_prices
    for t in range(1, n_days):
        prices[t] = prices[t - 1] * (1.0 + simulated_returns[t])

    df = pd.DataFrame(np.round(prices, 2), columns=assets)
    df.insert(0, 'Date', dates)
    return df


def calculate_daily_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily returns from closing prices using the exact formula:
    daily_return = (current_price - previous_price) / previous_price
    """
    numeric_prices = price_df.select_dtypes(include=[np.number])
    # Exact relative return calculation
    returns = (numeric_prices - numeric_prices.shift(1)) / numeric_prices.shift(1)
    returns = returns.dropna()
    return returns


def calculate_asset_statistics(returns_df: pd.DataFrame):
    """
    Calculate mean daily return and standard deviation for each individual asset.
    """
    mean_returns = returns_df.mean()
    std_returns = returns_df.std()
    summary = pd.DataFrame({
        "Mean Daily Return": mean_returns,
        "Daily Std Dev (Risk)": std_returns,
        "Annualised Return (252d)": mean_returns * 252,
        "Annualised Volatility (252d)": std_returns * np.sqrt(252)
    })
    return summary, mean_returns, std_returns


def calculate_covariance_and_correlation(returns_df: pd.DataFrame):
    """
    Calculate covariance matrix (Sigma) and correlation matrix.
    """
    cov_matrix = returns_df.cov()
    corr_matrix = returns_df.corr()
    return cov_matrix, corr_matrix


def compute_portfolio_metrics(weights: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
    """
    Calculate portfolio mathematics using exact matrix operations:
    - Expected Return: w.T @ mu
    - Variance: w.T @ Sigma @ w
    - Standard Deviation: sqrt(w.T @ Sigma @ w)
    Also annualises with 252 trading days.
    """
    w = np.array(weights).reshape(-1, 1)
    mu_vec = np.array(mu).reshape(-1, 1)
    cov_mat = np.array(sigma)

    # Exact matrix operations
    expected_daily_return = float((w.T @ mu_vec).item())
    daily_variance = float((w.T @ cov_mat @ w).item())
    daily_std = math.sqrt(max(0.0, daily_variance))

    # Annualised metrics (252 trading days)
    annualised_return = expected_daily_return * 252
    annualised_volatility = daily_std * math.sqrt(252)

    return {
        "expected_daily_return": expected_daily_return,
        "daily_variance": daily_variance,
        "daily_std": daily_std,
        "annualised_return": annualised_return,
        "annualised_volatility": annualised_volatility
    }


def run_monte_carlo_simulation(
    mu: np.ndarray,
    sigma: np.ndarray,
    weights: np.ndarray,
    num_simulations: int = 10000,
    trading_days: int = 252,
    seed: int = 42,
    batch_size: int = 5000
) -> np.ndarray:
    """
    One-year Monte Carlo simulation using Cholesky decomposition to preserve asset covariance.
    Generates simulated daily price paths and compounds returns over 252 trading days.
    Processes paths in memory-safe batches (default batch_size=5,000) to support arbitrary simulation counts
    without excessive transient memory spikes while preserving covariance structure.
    """
    if num_simulations <= 0 or trading_days <= 0:
        raise ValueError("Simulation count and trading days must be positive integers.")

    n_assets = len(weights)
    w = np.array(weights, dtype=np.float64).reshape(-1)
    mu_vec = np.array(mu, dtype=np.float64).reshape(-1)
    cov_mat = np.array(sigma, dtype=np.float64)

    if len(mu_vec) != n_assets or cov_mat.shape != (n_assets, n_assets):
        raise ValueError("Portfolio weights, expected returns, and covariance matrix dimensions do not match.")
    if not (np.isfinite(w).all() and np.isfinite(mu_vec).all() and np.isfinite(cov_mat).all()):
        raise ValueError("Monte Carlo simulation inputs contain non-finite (NaN/Inf) values.")

    cov_sym = 0.5 * (cov_mat + cov_mat.T)
    try:
        min_eig = float(np.min(np.linalg.eigvalsh(cov_sym)))
    except np.linalg.LinAlgError as exc:
        raise ValueError("Covariance matrix is numerically invalid for Monte Carlo simulation.") from exc

    if not np.isfinite(min_eig) or min_eig < -1e-10:
        raise ValueError("Covariance matrix is numerically invalid for Monte Carlo simulation.")

    # Cholesky decomposition: Sigma = L @ L.T
    try:
        cholesky_l = np.linalg.cholesky(cov_sym)
    except np.linalg.LinAlgError:
        try:
            jitter = 1e-10 * np.eye(n_assets)
            cholesky_l = np.linalg.cholesky(cov_sym + jitter)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Covariance matrix is numerically invalid for Monte Carlo simulation.") from exc

    rng = np.random.default_rng(seed)

    # Pre-allocate 1D output array (~8 MB for 1,000,000 simulations)
    simulated_annual_returns = np.empty(num_simulations, dtype=np.float64)

    # Process in memory-bounded batches with in-place array updates to prevent multi-GB transient spikes
    for start_idx in range(0, num_simulations, batch_size):
        end_idx = min(start_idx + batch_size, num_simulations)
        batch_n = end_idx - start_idx

        # Standard normal random shocks for this batch: (batch_n, trading_days, n_assets)
        standard_normals = rng.standard_normal(size=(batch_n, trading_days, n_assets))

        # Transform independent shocks into correlated asset returns: R_t = mu + Z_t @ L.T
        correlated_returns = standard_normals @ cholesky_l.T
        del standard_normals
        correlated_returns += mu_vec

        # Portfolio daily returns across this batch: (batch_n, trading_days)
        portfolio_daily_returns = correlated_returns @ w
        del correlated_returns
        portfolio_daily_returns += 1.0

        # One-year compounded portfolio return: prod(1 + r_t) - 1
        simulated_annual_returns[start_idx:end_idx] = np.prod(portfolio_daily_returns, axis=1) - 1.0
        del portfolio_daily_returns

    return simulated_annual_returns


@st.cache_data(show_spinner=False, max_entries=16)
def run_cached_monte_carlo(
    mu_tuple: tuple,
    cov_tuple: tuple,
    weights_tuple: tuple,
    num_simulations: int,
    trading_days: int,
    seed: int,
) -> np.ndarray:
    """
    Cached Monte Carlo execution wrapper keyed only on model/simulation inputs.
    Loss threshold changes bypass regeneration and reuse the simulated return distribution.
    """
    mu_arr = np.array(mu_tuple, dtype=np.float64)
    n_assets = len(mu_arr)
    cov_arr = np.array(cov_tuple, dtype=np.float64).reshape(n_assets, n_assets)
    w_arr = np.array(weights_tuple, dtype=np.float64)
    return run_monte_carlo_simulation(
        mu=mu_arr,
        sigma=cov_arr,
        weights=w_arr,
        num_simulations=num_simulations,
        trading_days=trading_days,
        seed=seed,
    )


def check_normality(data_series: np.ndarray):
    """
    Perform the Shapiro-Wilk normality test using SciPy.
    """
    # Use up to 5000 samples for Shapiro-Wilk test (SciPy standard recommendation)
    sample_data = data_series[:5000] if len(data_series) > 5000 else data_series
    stat, p_value = stats.shapiro(sample_data)
    return stat, p_value


def validate_and_process_dataset(df: pd.DataFrame):
    """
    Validates and prepares the price dataset:
    - Guards against None, empty, or header-only CSV inputs
    - Enforces strict whitelisted Date/Datetime column detection
    - Rejects missing/invalid dates and duplicates cleanly
    - Enforces chronological sorting
    - Verifies 4 to 6 strictly numeric, non-boolean, finite, positive (> 0) asset columns
    - Verifies sufficient observations, finite returns, non-zero asset variance, and Cholesky readiness
    """
    if df is None or not isinstance(df, pd.DataFrame):
        return False, "Please upload a CSV file containing a valid Date column and numeric stock prices.", None, None, {}
    if len(df.columns) == 0:
        return False, "The uploaded CSV file is empty. Please provide a Date column and 4 to 6 stock price columns.", None, None, {}
    if df.empty:
        return False, "The dataset contains headers only and no price data rows.", None, None, {}

    df = df.copy()

    # Strict whitelisted date column matching (never match substrings like 'time' in 'Sentiment')
    date_whitelist = ("date", "datetime", "timestamp")
    col_lookup = {str(col).strip().lower(): col for col in df.columns}
    date_col = None
    for candidate in date_whitelist:
        if candidate in col_lookup:
            date_col = col_lookup[candidate]
            break

    if not date_col:
        return (
            False,
            "Please upload a CSV file containing a valid Date column ('Date', 'Datetime', or 'Timestamp').",
            None,
            None,
            {},
        )

    if pd.api.types.is_numeric_dtype(df[date_col]) or pd.api.types.is_bool_dtype(df[date_col]):
        return (
            False,
            f"The Date column '{date_col}' must contain calendar dates (e.g., YYYY-MM-DD), not numeric or boolean values.",
            None,
            None,
            {},
        )

    if df[date_col].isna().any():
        return False, f"The Date column '{date_col}' contains missing or blank dates.", None, None, {}

    try:
        parsed_dates = pd.to_datetime(df[date_col], errors="raise")
    except Exception:
        return (
            False,
            f"Could not parse dates in column '{date_col}'. Please ensure dates use a consistent format (e.g., YYYY-MM-DD).",
            None,
            None,
            {},
        )

    if parsed_dates.isna().any():
        return False, f"The Date column '{date_col}' contains invalid or unrecognized dates.", None, None, {}

    df[date_col] = parsed_dates

    dupes = int(df[date_col].duplicated().sum())
    if dupes > 0:
        df = df.drop_duplicates(subset=[date_col])

    # Strictly sort chronologically by date
    df = df.sort_values(by=date_col).reset_index(drop=True)

    # All non-date columns must be valid numeric asset prices (4 to 6 assets)
    asset_cols = [c for c in df.columns if c != date_col]
    if len(asset_cols) < 4 or len(asset_cols) > 6:
        return (
            False,
            f"Please include between 4 and 6 stock price columns (excluding '{date_col}'). Found: {len(asset_cols)}.",
            None,
            None,
            {},
        )

    for col in asset_cols:
        if pd.api.types.is_bool_dtype(df[col]) or df[col].dropna().map(lambda v: isinstance(v, (bool, np.bool_))).any():
            return (
                False,
                f"Asset column '{col}' contains boolean values. Asset prices must be positive numeric values.",
                None,
                None,
                {},
            )

        missing_in_col = int(df[col].isna().sum())
        if missing_in_col > 0:
            return (
                False,
                f"Asset column '{col}' contains {missing_in_col} missing (NaN) price value(s). Complete historical prices are required.",
                None,
                None,
                {},
            )

        try:
            parsed_col = pd.to_numeric(df[col], errors="raise")
        except (ValueError, TypeError):
            coerced = pd.to_numeric(df[col], errors="coerce")
            bad_samples = df.loc[coerced.isna(), col].astype(str).unique()[:3]
            sample_str = ", ".join(repr(val) for val in bad_samples)
            return (
                False,
                f"Asset column '{col}' contains non-numeric value(s) (e.g., {sample_str}). Asset prices must be positive numeric values.",
                None,
                None,
                {},
            )

        if parsed_col.isna().any():
            return False, f"Asset column '{col}' contains missing values. Asset prices must be positive numeric values.", None, None, {}

        vals = parsed_col.to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            return False, f"Asset column '{col}' contains invalid infinite (+/-inf) values. Asset prices must be positive numeric values.", None, None, {}

        non_pos = int((vals <= 0).sum())
        if non_pos > 0:
            return (
                False,
                f"Asset prices must be positive numeric values. Asset column '{col}' contains {non_pos} non-positive (<= 0) value(s).",
                None,
                None,
                {},
            )

        df[col] = vals

    # Require sufficient historical observations for return covariance estimation and Shapiro-Wilk (N >= 3 returns)
    min_required_days = max(4, len(asset_cols) + 2)
    if len(df) < min_required_days:
        return (
            False,
            f"The selected dataset does not contain enough observations for reliable risk analysis. "
            f"Found {len(df)} trading days; at least {min_required_days} rows are required for {len(asset_cols)} assets.",
            None,
            None,
            {},
        )

    # Verify finite daily returns, non-zero asset variance, and valid covariance/Cholesky structure
    check_returns = (df[asset_cols] - df[asset_cols].shift(1)) / df[asset_cols].shift(1)
    check_returns = check_returns.dropna()
    if len(check_returns) < 3 or not np.isfinite(check_returns.to_numpy(dtype=np.float64)).all():
        return (
            False,
            "The selected dataset does not contain enough valid observations or produces non-finite daily returns.",
            None,
            None,
            {},
        )

    zero_var_assets = [
        c for c in asset_cols
        if float(check_returns[c].std()) == 0.0 or not np.isfinite(float(check_returns[c].std()))
    ]
    if zero_var_assets:
        return (
            False,
            f"Asset {', '.join(zero_var_assets)} has zero return variance and cannot be included in correlation-based portfolio analysis.",
            None,
            None,
            {},
        )

    cov_arr = check_returns.cov().to_numpy(dtype=np.float64)
    corr_arr = check_returns.corr().to_numpy(dtype=np.float64)
    if not np.isfinite(cov_arr).all() or not np.isfinite(corr_arr).all():
        return False, "Covariance or correlation matrix contains non-finite values.", None, None, {}

    cov_sym = 0.5 * (cov_arr + cov_arr.T)
    try:
        min_eig = float(np.min(np.linalg.eigvalsh(cov_sym)))
        if not np.isfinite(min_eig) or min_eig < -1e-10:
            return False, "Covariance matrix is numerically invalid for Monte Carlo simulation.", None, None, {}
        try:
            np.linalg.cholesky(cov_sym)
        except np.linalg.LinAlgError:
            np.linalg.cholesky(cov_sym + 1e-10 * np.eye(len(asset_cols)))
    except np.linalg.LinAlgError:
        return False, "Covariance matrix is numerically invalid for Monte Carlo simulation.", None, None, {}

    validation_info = {
        "date_col": date_col,
        "start_date": df[date_col].min().strftime('%Y-%m-%d'),
        "end_date": df[date_col].max().strftime('%Y-%m-%d'),
        "trading_days": len(df),
        "num_assets": len(asset_cols),
        "asset_names": asset_cols,
        "missing_values": 0,
        "duplicates_dropped": dupes
    }
    return True, "Dataset validated successfully.", df, asset_cols, validation_info


# -----------------------------------------------------------------------------
# 2. STREAMLIT APPLICATION USER INTERFACE
# -----------------------------------------------------------------------------

def main():
    # --- APPLICATION HEADER ---
    st.title("Portfolio Risk Analyser")
    st.write(
        "Analyze the risk and expected performance of a portfolio using historical NSE stock data "
        "and Monte Carlo simulation."
    )

    st.markdown(
        "**How to use:**  \n"
        "1. Select your stocks.  \n"
        "2. Set the portfolio weights.  \n"
        "3. Review portfolio risk and return.  \n"
        "4. Use the simulation to understand possible one-year outcomes."
    )
    st.divider()

    # --- SIDEBAR CONTAINERS (Portfolio -> Simulation -> Data) ---
    st.sidebar.header("Controls")
    portfolio_container = st.sidebar.container()
    simulation_container = st.sidebar.container()
    data_container = st.sidebar.container()

    # --- DATA SOURCE SELECTION (Populated inside Data section) ---
    price_df = None
    is_real_data = False
    real_csv_path = "data/real_nse_stock_prices.csv"

    with data_container:
        st.subheader("Data")
        data_option = st.radio(
            "Data source:",
            ("Real NSE Market Data (Default)", "Upload Custom CSV", "Load sample_prices.csv (Fallback)"),
            index=0
        )

        if data_option == "Real NSE Market Data (Default)":
            try:
                price_df = pd.read_csv(real_csv_path)
                is_real_data = True
            except Exception as e:
                st.error(f"Real dataset '{real_csv_path}' is unavailable ({e}). Using fallback sample data.")
                price_df = generate_sample_dataset()

        elif data_option == "Upload Custom CSV":
            uploaded_file = st.file_uploader(
                "Upload Daily Closing Prices (CSV)",
                type=["csv"],
                help="CSV must contain a Date column and 4 to 6 numeric stock price columns."
            )
            if uploaded_file is not None:
                try:
                    if getattr(uploaded_file, "size", None) == 0:
                        st.error("Please upload a non-empty CSV file containing a valid Date column and numeric stock prices.")
                        st.stop()
                    price_df = pd.read_csv(uploaded_file)
                except Exception as e:
                    st.error(
                        "Please upload a valid CSV file containing a Date column and numeric stock prices. "
                        f"Details: {e}"
                    )
                    st.stop()
            else:
                st.info("Awaiting CSV upload. Showing Real NSE data in the meantime.")
                try:
                    price_df = pd.read_csv(real_csv_path)
                    is_real_data = True
                except Exception:
                    price_df = generate_sample_dataset()

        elif data_option == "Load sample_prices.csv (Fallback)":
            try:
                price_df = pd.read_csv("sample_prices.csv")
                st.warning("Loaded sample_prices.csv (synthetic demo data).")
            except Exception:
                st.warning("sample_prices.csv not found. Using built-in demo generator.")
                price_df = generate_sample_dataset()

    if price_df is None:
        st.error("Please upload a CSV file containing a valid Date column and numeric stock prices.")
        st.stop()

    # Validate & process loaded dataset
    valid, val_msg, clean_df, all_numeric_cols, val_info = validate_and_process_dataset(price_df)
    if not valid:
        st.error(val_msg)
        st.stop()

    price_df = clean_df
    date_col = val_info["date_col"]

    with data_container:
        date_start_fmt = pd.to_datetime(val_info["start_date"]).strftime("%d %b %Y")
        date_end_fmt = pd.to_datetime(val_info["end_date"]).strftime("%d %b %Y")
        source_label = "NSE historical market data" if is_real_data else data_option
        st.caption(
            f"**Active dataset:** {source_label}  \n"
            f"**Trading sessions:** {val_info['trading_days']}  \n"
            f"**Date range:** {date_start_fmt} – {date_end_fmt}"
        )

    # --- PORTFOLIO SELECTION & WEIGHTS (Sidebar: Portfolio section) ---
    with portfolio_container:
        st.subheader("Portfolio")
        selected_assets = st.multiselect(
            "Select stocks:",
            options=all_numeric_cols,
            default=all_numeric_cols,
            help="Choose between 4 and 6 stocks to include in the portfolio."
        )

        if len(selected_assets) < 4 or len(selected_assets) > 6:
            st.error(f"Please select between 4 and 6 stocks. Currently selected: {len(selected_assets)}.")
            st.stop()

        numeric_cols = list(selected_assets)
        raw_weights = []
        default_equal_weight = 100.0 / len(numeric_cols)
        dataset_sig = f"{data_option}_{'_'.join(numeric_cols)}"
        weight_keys = [f"weight_{dataset_sig}_{asset}" for asset in numeric_cols]

        def reset_equal_weights():
            for k in weight_keys:
                st.session_state[k] = float(round(default_equal_weight, 2))

        st.markdown("**Portfolio weights (%)**")
        for asset in numeric_cols:
            k = f"weight_{dataset_sig}_{asset}"
            if k not in st.session_state:
                st.session_state[k] = float(round(default_equal_weight, 2))
            w_val = st.number_input(
                f"Weight for {asset} (%)",
                min_value=0.0,
                max_value=100.0,
                step=1.0,
                key=k
            )
            raw_weights.append(w_val)

        st.button("Reset Equal Weights", on_click=reset_equal_weights, width="stretch")

        total_raw_weight = sum(raw_weights)
        is_valid_weight = abs(total_raw_weight - 100.0) <= 0.05

        if total_raw_weight == 0:
            st.error("Portfolio weights must add up to 100%. Defaulting to equal weights.")
            normalized_weights = np.ones(len(numeric_cols)) / len(numeric_cols)
        else:
            normalized_weights = np.array(raw_weights) / total_raw_weight

        display_total_pct = 100.00 if is_valid_weight else total_raw_weight
        st.caption(f"Total Portfolio Weight: {display_total_pct:.2f}%")

    # --- SIMULATION SETTINGS (Sidebar: Simulation section) ---
    with simulation_container:
        st.subheader("Simulation")
        mc_simulations_input = st.number_input(
            "Number of Monte Carlo simulations:",
            min_value=1000,
            max_value=5000000,
            value=10000,
            step=1000,
            format="%d",
            help="Enter any integer between 1,000 and 5,000,000 (memory-safe limit)."
        )

        try:
            mc_simulations = int(mc_simulations_input)
            if mc_simulations < 1000:
                mc_simulations = 1000
            elif mc_simulations > 5000000:
                mc_simulations = 5000000
        except (ValueError, TypeError):
            mc_simulations = 10000

        loss_threshold_pct = st.slider(
            "Loss threshold (%):",
            min_value=1.0,
            max_value=40.0,
            value=10.0,
            step=1.0,
            help="Threshold used to measure the probability of a negative annual outcome worse than this level."
        )

        random_seed = st.number_input(
            "Random seed:",
            min_value=1,
            max_value=99999,
            value=42,
            step=1
        )

    # -------------------------------------------------------------------------
    # CORE CALCULATIONS (Preserved Quantitative Engine)
    # -------------------------------------------------------------------------
    returns_df = calculate_daily_returns(price_df[numeric_cols])
    stats_summary, mu_series, std_series = calculate_asset_statistics(returns_df)
    cov_matrix, corr_matrix = calculate_covariance_and_correlation(returns_df)

    mu_vector = mu_series.values
    cov_array = cov_matrix.values
    port_metrics = compute_portfolio_metrics(normalized_weights, mu_vector, cov_array)

    # Run (or reuse cached) Monte Carlo simulation — Loss Threshold excluded from cache key
    try:
        sim_annual_returns = run_cached_monte_carlo(
            mu_tuple=tuple(float(x) for x in mu_vector),
            cov_tuple=tuple(float(x) for x in cov_array.ravel()),
            weights_tuple=tuple(float(x) for x in normalized_weights),
            num_simulations=mc_simulations,
            trading_days=252,
            seed=int(random_seed),
        )
    except ValueError as e:
        st.error(f"Simulation could not be completed: {e}")
        st.stop()

    mean_sim_return = float(np.mean(sim_annual_returns))
    median_sim_return = float(np.median(sim_annual_returns))
    prob_any_loss = float(np.mean(sim_annual_returns < 0.0))
    prob_threshold_loss = float(np.mean(sim_annual_returns <= -(loss_threshold_pct / 100.0)))
    var_95 = float(np.percentile(sim_annual_returns, 5.0))

    # Diversification calculations
    weighted_avg_vol = float(np.sum(normalized_weights * (std_series.values * math.sqrt(252))))
    actual_port_vol = port_metrics["annualised_volatility"]
    diversification_reduction = weighted_avg_vol - actual_port_vol
    if abs(diversification_reduction) < 1e-9:
        diversification_reduction = 0.0

    # Normality check calculation (for Calculation Details)
    hist_portfolio_returns = returns_df[numeric_cols].values @ normalized_weights
    shapiro_stat, shapiro_p = check_normality(hist_portfolio_returns)

    # -------------------------------------------------------------------------
    # PORTFOLIO SETUP SECTION
    # -------------------------------------------------------------------------
    st.subheader("Portfolio Setup")
    st.write("Select the assets you want in your portfolio and assign how much of your portfolio is invested in each asset.")

    setup_col1, setup_col2 = st.columns([1.2, 1])
    with setup_col1:
        setup_df = pd.DataFrame({
            "Stock": numeric_cols,
            "Weight": [f"{w * 100:.2f}%" for w in normalized_weights]
        })
        st.dataframe(setup_df, width="stretch", hide_index=True)

    with setup_col2:
        st.metric("Total Portfolio Weight", f"{display_total_pct:.2f}%")
        if is_valid_weight:
            st.success("Portfolio weights are valid.")
        else:
            st.warning(
                f"Portfolio weights must add up to 100%. The entered weights sum to {total_raw_weight:.2f}%. "
                "Weights have been scaled to 100.00% for analysis. Adjust the weights in the sidebar so their sum equals 100%."
            )

        if val_info.get("duplicates_dropped", 0) > 0:
            st.info(f"Note: {val_info['duplicates_dropped']} duplicate date row(s) were removed during data validation.")

    st.divider()

    # -------------------------------------------------------------------------
    # PORTFOLIO SUMMARY (EXECUTIVE SUMMARY)
    # -------------------------------------------------------------------------
    st.subheader("Portfolio Summary")
    ann_ret = port_metrics["annualised_return"]
    ann_vol = port_metrics["annualised_volatility"]

    sum_col1, sum_col2, sum_col3, sum_col4 = st.columns(4)
    with sum_col1:
        st.metric("Expected Annual Return", f"{ann_ret:.2%}")
        st.caption("Estimated average one-year return based on historical daily performance.")

    with sum_col2:
        st.metric("Annual Portfolio Volatility", f"{ann_vol:.2%}")
        st.caption("Annualized standard deviation measuring the uncertainty of portfolio returns.")

    with sum_col3:
        st.metric("Probability of Loss", f"{prob_any_loss:.2%}")
        st.caption("Simulated probability that the portfolio records a negative return over one year.")

    with sum_col4:
        st.metric("Monte Carlo 95% VaR", f"{var_95:.2%}")
        st.caption("The 5th percentile of simulated returns: 95% of simulated one-year outcomes were at or above this return.")

    st.divider()

    # -------------------------------------------------------------------------
    # FIVE CLEAN NAVIGATION TABS
    # -------------------------------------------------------------------------
    tab_overview, tab_stocks, tab_corr, tab_sim, tab_div = st.tabs([
        "Overview",
        "Stock Analysis",
        "Correlation",
        "Risk Simulation",
        "Diversification"
    ])

    # =========================================================================
    # TAB 1: OVERVIEW
    # =========================================================================
    with tab_overview:
        st.subheader("Portfolio Overview")
        st.markdown(
            f"- **Portfolio Analyzed:** {len(numeric_cols)} assets ({', '.join(numeric_cols)}) weighted according to the selected allocation.  \n"
            f"- **Expected Return:** **{ann_ret:.2%}** annualized return estimated from historical daily performance.  \n"
            f"- **Risk Profile:** **{ann_vol:.2%}** Annual Portfolio Volatility, reflecting historical return variability.  \n"
            f"- **Probability of Loss:** **{prob_any_loss:.2%}** simulated probability of finishing the one-year period with a loss (< 0%).  \n"
            f"- **Simulation Indication:** Monte Carlo 95% VaR is **{var_95:.2%}**, indicating 95% of simulated one-year outcomes equaled or exceeded this level."
        )

        st.subheader("Historical Price Performance (Base = 100)")
        st.caption("Normalized price trajectory of each selected asset over the sample period, rebased to 100 on day one.")
        norm_prices = (price_df[numeric_cols] / price_df[numeric_cols].iloc[0]) * 100.0
        if date_col and date_col in price_df.columns:
            norm_prices.index = pd.to_datetime(price_df[date_col])
        st.line_chart(norm_prices)

        st.subheader("Dataset Information")
        date_range_str = (
            f"{pd.to_datetime(val_info['start_date']).strftime('%d %b %Y')} – "
            f"{pd.to_datetime(val_info['end_date']).strftime('%d %b %Y')}"
        )
        dataset_info_df = pd.DataFrame({
            "Field": [
                "Data source",
                "Number of assets",
                "Trading sessions",
                "Return observations",
                "Date range"
            ],
            "Value": [
                "NSE historical market data" if is_real_data else str(data_option),
                str(len(numeric_cols)),
                str(val_info["trading_days"]),
                str(len(returns_df)),
                date_range_str
            ]
        })
        st.dataframe(dataset_info_df, width="stretch", hide_index=True)

    # =========================================================================
    # TAB 2: STOCK ANALYSIS
    # =========================================================================
    with tab_stocks:
        st.subheader("Individual Stock Performance and Risk")
        st.write("Review the historical return and volatility of each selected stock before combining them into a portfolio.")

        stock_table = pd.DataFrame({
            "Stock": numeric_cols,
            "Average Daily Return": [f"{mu_series[c]:.2%}" for c in numeric_cols],
            "Annual Return": [f"{mu_series[c] * 252:.2%}" for c in numeric_cols],
            "Daily Volatility": [f"{std_series[c]:.2%}" for c in numeric_cols],
            "Annual Volatility": [f"{std_series[c] * math.sqrt(252):.2%}" for c in numeric_cols]
        })
        st.dataframe(stock_table, width="stretch", hide_index=True)
        st.write("Volatility measures the fluctuation in an asset's returns, where higher volatility indicates greater price uncertainty.")

        fig_stocks, ax_stocks = plt.subplots(figsize=(8.5, 4.0))
        fig_stocks.patch.set_facecolor("white")
        ax_stocks.set_facecolor("white")

        x_idx = np.arange(len(numeric_cols))
        bar_width = 0.36
        ann_rets_pct = [mu_series[c] * 252 * 100.0 for c in numeric_cols]
        ann_vols_pct = [std_series[c] * math.sqrt(252) * 100.0 for c in numeric_cols]

        ax_stocks.bar(x_idx - bar_width / 2, ann_rets_pct, bar_width, label="Annual Return (%)", color="#2C5E8A")
        ax_stocks.bar(x_idx + bar_width / 2, ann_vols_pct, bar_width, label="Annual Volatility (%)", color="#C94A4A", alpha=0.85)

        ax_stocks.axhline(0.0, color="#666666", linewidth=0.9, linestyle="-")
        ax_stocks.set_xticks(x_idx)
        ax_stocks.set_xticklabels(numeric_cols, fontsize=9)
        ax_stocks.set_ylabel("Percentage (%)", fontsize=10)
        ax_stocks.set_title("Annualized Return vs. Volatility by Stock", fontsize=11, pad=10)
        ax_stocks.grid(axis="y", linestyle=":", alpha=0.5)
        ax_stocks.spines["top"].set_visible(False)
        ax_stocks.spines["right"].set_visible(False)
        ax_stocks.legend(loc="best", fontsize=9, frameon=False)
        fig_stocks.tight_layout()
        st.pyplot(fig_stocks)
        plt.close(fig_stocks)

        with st.expander("Calculation Details"):
            st.markdown(
                "- **Daily Return:** $(P_t - P_{t-1}) / P_{t-1}$\n"
                "- **Annual Return:** $\\text{Average Daily Return} \\times 252$\n"
                "- **Daily Volatility:** Sample standard deviation ($ddof=1$)\n"
                "- **Annual Volatility:** $\\text{Daily Volatility} \\times \\sqrt{252}$"
            )
            st.markdown("**First 8 Days of Daily Returns**")
            st.dataframe(returns_df.head(8).style.format("{:.2%}"), width="stretch")

    # =========================================================================
    # TAB 3: CORRELATION
    # =========================================================================
    with tab_corr:
        st.subheader("Correlation Between Assets")
        st.write("Correlation measures how two assets tend to move relative to each other.")
        st.markdown(
            "- **+1**: Assets tend to move together.\n"
            "- **0**: Little linear relationship.\n"
            "- **-1**: Assets tend to move in opposite directions."
        )

        fig_corr, ax_corr = plt.subplots(figsize=(7.2, 5.2))
        fig_corr.patch.set_facecolor("white")
        cax = ax_corr.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
        cbar = fig_corr.colorbar(cax, ax=ax_corr, fraction=0.046, pad=0.04)
        cbar.set_label("Correlation Coefficient", fontsize=10)

        ax_corr.set_xticks(range(len(numeric_cols)))
        ax_corr.set_yticks(range(len(numeric_cols)))
        ax_corr.set_xticklabels(numeric_cols, rotation=35, ha="right", fontsize=10)
        ax_corr.set_yticklabels(numeric_cols, fontsize=10)

        for i in range(len(numeric_cols)):
            for j in range(len(numeric_cols)):
                val = corr_matrix.iloc[i, j]
                text_color = "white" if abs(val) > 0.55 else "black"
                ax_corr.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontweight="bold", fontsize=9)

        ax_corr.set_title("Asset Return Correlation Heatmap", fontsize=12, pad=12)
        fig_corr.tight_layout()
        st.pyplot(fig_corr)
        plt.close(fig_corr)

        st.write("Lower correlation between assets can improve diversification because the assets do not always move in the same direction.")

        with st.expander("Calculation Details"):
            st.markdown("Pearson correlation is defined as $\\rho_{ij} = \\frac{\\text{Cov}(R_i, R_j)}{\\sigma_i \\sigma_j}$.")
            col_c1, col_c2 = st.columns(2)
            with col_c1:
                st.markdown("**Correlation Matrix**")
                st.dataframe(corr_matrix.style.format("{:.2f}"), width="stretch")
            with col_c2:
                st.markdown("**Covariance Matrix (Daily)**")
                st.dataframe(cov_matrix.style.format("{:.6f}"), width="stretch")

    # =========================================================================
    # TAB 4: RISK SIMULATION
    # =========================================================================
    with tab_sim:
        st.subheader("One-Year Risk Simulation")
        st.caption("What could happen to this portfolio over the next year?")

        st.write(
            f"**Number of Simulations:** {mc_simulations:,} | "
            f"**Loss Threshold:** {loss_threshold_pct:.0f}%"
        )
        st.write("The model generates many possible one-year portfolio outcomes using the historical return behavior of the selected assets.")

        fig_mc, ax_mc = plt.subplots(figsize=(8.8, 4.4))
        fig_mc.patch.set_facecolor("white")
        ax_mc.set_facecolor("white")

        n_bins = 50
        counts, bins, patches = ax_mc.hist(
            sim_annual_returns * 100.0,
            bins=n_bins,
            density=True,
            color="#2C5E8A",
            alpha=0.78,
            edgecolor="white",
            linewidth=0.5
        )

        for patch in patches:
            bin_mid = patch.get_x() + 0.5 * patch.get_width()
            if bin_mid <= -loss_threshold_pct:
                patch.set_facecolor("#C94A4A")
            elif bin_mid <= 0.0:
                patch.set_facecolor("#E09F3E")

        ax_mc.axvline(mean_sim_return * 100.0, color="#2E7D32", linestyle="-", linewidth=1.8, label=f"Simulated Mean: {mean_sim_return:.2%}")
        ax_mc.axvline(0.0, color="#D97706", linestyle="--", linewidth=1.6, label="Break-Even (0.00%)")
        ax_mc.axvline(-loss_threshold_pct, color="#B91C1C", linestyle=":", linewidth=1.8, label=f"Loss Threshold (-{loss_threshold_pct:.0f}%)")

        ax_mc.set_title(f"Simulated One-Year Portfolio Return Distribution ({mc_simulations:,} Runs)", fontsize=11, pad=10)
        ax_mc.set_xlabel("One-Year Portfolio Return (%)", fontsize=10)
        ax_mc.set_ylabel("Probability Density", fontsize=10)
        ax_mc.grid(axis="y", linestyle=":", alpha=0.5)
        ax_mc.spines["top"].set_visible(False)
        ax_mc.spines["right"].set_visible(False)
        ax_mc.legend(loc="upper right", fontsize=9, frameon=False)
        fig_mc.tight_layout()
        st.pyplot(fig_mc)
        plt.close(fig_mc)

        sim_col1, sim_col2, sim_col3 = st.columns(3)
        with sim_col1:
            st.metric("Probability of Loss", f"{prob_any_loss:.2%}")
            st.caption("Percentage of simulated one-year outcomes where the portfolio return is below 0%.")

        with sim_col2:
            st.metric(f"Loss Exceeding {loss_threshold_pct:.0f}% Threshold", f"{prob_threshold_loss:.2%}")
            st.caption(f"Percentage of simulated outcomes with a loss worse than -{loss_threshold_pct:.0f}%.")

        with sim_col3:
            st.metric("Monte Carlo 95% VaR", f"{var_95:.2%}")
            st.caption("The 5th percentile of simulated one-year portfolio returns.")

        st.markdown(
            f"- **Probability of loss:** {prob_any_loss:.2%} of simulated one-year outcomes resulted in a negative return.\n"
            f"- **Probability of loss exceeding {loss_threshold_pct:.0f}%:** {prob_threshold_loss:.2%} of simulated outcomes fell below -{loss_threshold_pct:.0f}%.\n"
            f"- **Monte Carlo 95% VaR:** {var_95:.2%} (95% of simulated one-year outcomes equaled or exceeded this return level)."
        )

        st.caption(
            f"Mean Simulated Return: {mean_sim_return:.2%} | Median Simulated Return: {median_sim_return:.2%}"
        )

        with st.expander("Calculation Details"):
            st.markdown(
                "**Monte Carlo Methodology (Cholesky Decomposition):**  \n"
                "Generate correlated daily returns for 252 trading days and repeat the process for the selected number of simulations.\n"
                "1. Factor the covariance matrix: $\\boldsymbol{\\Sigma} = \\mathbf{L} \\mathbf{L}^T$.\n"
                "2. Generate independent standard normal shocks $\\mathbf{Z}_t \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I})$.\n"
                "3. Compute correlated daily asset returns: $\\mathbf{R}_t = \\boldsymbol{\\mu} + \\mathbf{L} \\mathbf{Z}_t$.\n"
                "4. Daily portfolio return: $r_{p,t} = \\mathbf{w}^T \\mathbf{R}_t$.\n"
                "5. Compounded 1-year return: $\\prod_{t=1}^{252} (1 + r_{p,t}) - 1$."
            )
            st.divider()
            st.markdown("**Normality Check of Historical Daily Returns (Shapiro-Wilk Test)**")
            n_col1, n_col2 = st.columns(2)
            n_col1.metric("Shapiro-Wilk Statistic (W)", f"{shapiro_stat:.4f}")
            n_col2.metric("p-value", f"{shapiro_p:.4e}")

            alpha = 0.05
            if shapiro_p < alpha:
                st.write(f"Since p-value ({shapiro_p:.4e}) < {alpha}, we reject normality; historical returns exhibit fat tails or skewness.")
            else:
                st.write(f"Since p-value ({shapiro_p:.4e}) >= {alpha}, there is insufficient statistical evidence to reject normality at the 5% level.")

            fig_norm, (ax_hist, ax_qq) = plt.subplots(1, 2, figsize=(9.2, 3.6))
            fig_norm.patch.set_facecolor("white")
            ax_hist.set_facecolor("white")
            ax_qq.set_facecolor("white")

            ax_hist.hist(hist_portfolio_returns, bins=30, density=True, alpha=0.65, color="#2C5E8A", edgecolor="white")
            fit_mu, fit_std = stats.norm.fit(hist_portfolio_returns)
            xmin, xmax = ax_hist.get_xlim()
            x_axis = np.linspace(xmin, xmax, 100)
            ax_hist.plot(x_axis, stats.norm.pdf(x_axis, fit_mu, fit_std), color="#C94A4A", linewidth=1.8, label="Normal Fit")
            ax_hist.set_title("Historical Daily Return Distribution", fontsize=10)
            ax_hist.set_xlabel("Daily Return")
            ax_hist.set_ylabel("Density")
            ax_hist.spines["top"].set_visible(False)
            ax_hist.spines["right"].set_visible(False)
            ax_hist.legend(fontsize=8, frameon=False)

            stats.probplot(hist_portfolio_returns, dist="norm", plot=ax_qq)
            ax_qq.set_title("Normal Q-Q Plot", fontsize=10)
            ax_qq.get_lines()[0].set_markersize(3.5)
            ax_qq.get_lines()[0].set_color("#2C5E8A")
            ax_qq.get_lines()[1].set_color("#C94A4A")
            ax_qq.spines["top"].set_visible(False)
            ax_qq.spines["right"].set_visible(False)

            fig_norm.tight_layout()
            st.pyplot(fig_norm)
            plt.close(fig_norm)

    # =========================================================================
    # TAB 5: DIVERSIFICATION
    # =========================================================================
    with tab_div:
        st.subheader("Diversification Analysis")
        st.write("Portfolio risk depends not only on the risk of individual assets, but also on how those assets move relative to each other.")

        div_col1, div_col2, div_col3 = st.columns(3)
        with div_col1:
            st.metric("Weighted Individual Volatility", f"{weighted_avg_vol:.2%}")
            st.caption("Weighted sum of individual stock volatilities.")
        with div_col2:
            st.metric("Annual Portfolio Volatility", f"{actual_port_vol:.2%}")
            st.caption("Actual volatility of the combined portfolio.")
        with div_col3:
            st.metric("Risk Reduction from Diversification", f"{diversification_reduction * 100:.2f} percentage points")
            st.caption("Difference between weighted individual and portfolio volatility.")

        st.markdown(
            f"- **Weighted individual volatility:** {weighted_avg_vol:.2%}\n"
            f"- **Annual Portfolio Volatility:** {actual_port_vol:.2%}\n"
            f"- **Risk reduction from diversification:** {diversification_reduction * 100:.2f} percentage points"
        )

        if diversification_reduction > 0.0:
            st.write(
                "When assets are not perfectly correlated, their price movements partially offset each other, "
                "reducing Annual Portfolio Volatility below the weighted average volatility of the individual assets."
            )
        else:
            st.write(
                "With 100.00% allocated to a single asset (or perfectly correlated assets), Annual Portfolio Volatility equals "
                "the weighted individual asset volatility, resulting in 0.00 percentage points of diversification reduction."
            )

        with st.expander("Calculation Details"):
            st.markdown(
                "**Portfolio Mathematics & Annualisation:**\n"
                "- **Expected Portfolio Return:** $\\mathbb{E}[R_p] = \\mathbf{w}^T \\boldsymbol{\\mu}$\n"
                "- **Portfolio Variance:** $\\sigma_p^2 = \\mathbf{w}^T \\boldsymbol{\\Sigma} \\mathbf{w} = "
                "\\sum_{i=1}^n w_i^2 \\sigma_i^2 + 2 \\sum_{i < j} w_i w_j \\rho_{ij} \\sigma_i \\sigma_j$\n"
                "- **Portfolio Standard Deviation:** $\\sigma_p = \\sqrt{\\mathbf{w}^T \\boldsymbol{\\Sigma} \\mathbf{w}}$\n"
                "- **Annualization (252 trading days):** Daily Return $\\times 252$, Daily Volatility $\\times \\sqrt{252}$"
            )
            st.markdown(
                f"Daily Expected Return: `{port_metrics['expected_daily_return']:.4%}` | "
                f"Daily Variance: `{port_metrics['daily_variance']:.8f}` | "
                f"Daily Volatility: `{port_metrics['daily_std']:.4%}`"
            )
            st.divider()
            st.markdown("**Viva Quick Reference**")
            st.markdown(
                "- **Q: What does `w.T @ Sigma @ w` compute?**  \n"
                "  It computes scalar portfolio variance $\\sigma_p^2$ incorporating individual variances and pairwise covariances.\n"
                "- **Q: Why use Cholesky decomposition in Monte Carlo?**  \n"
                "  Factoring $\\boldsymbol{\\Sigma} = \\mathbf{L}\\mathbf{L}^T$ transforms uncorrelated standard normal shocks $\\mathbf{Z}$ into $\\mathbf{L}\\mathbf{Z}$ with covariance $\\boldsymbol{\\Sigma}$.\n"
                "- **Q: Why annualize returns by 252 and volatility by $\\sqrt{252}$?**  \n"
                "  Mean return and variance scale linearly with trading days ($252$), so standard deviation scales with $\\sqrt{252}$."
            )

    # Footer
    st.divider()
    st.caption("Portfolio Risk Analyser | Academic Risk Analytics Dashboard")


if __name__ == "__main__":
    main()
