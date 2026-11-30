#!/usr/bin/env python3
"""
NSE Historical Data Downloader & Validator
-------------------------------------------
Downloads real historical daily closing prices for major NSE stocks
via Yahoo Finance (yfinance) and performs rigorous financial validation
before persisting to the project dataset.

Price Field Selection:
Auto-adjusted Close (`auto_adjust=True`) is used exclusively.
This accounts for all historical corporate actions, including stock splits
and dividends, preventing artificial price jumps or discontinuous returns.
"""

import argparse
import hashlib
import math
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

# =============================================================================
# DEFAULT CONFIGURATION
# (Adjust START_DATE, END_DATE, or TICKERS here for future history expansions)
# =============================================================================
START_DATE: str = "2015-01-01"
END_DATE: Optional[str] = None  # None defaults to current available trading date

TICKERS: List[str] = [
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "TCS.NS",
    "INFY.NS",
    "ITC.NS",
    "LT.NS",
]

DEFAULT_OUTPUT_PATH: str = "data/real_nse_stock_prices.csv"
DEFAULT_BACKUP_PATH: str = "data/real_nse_stock_prices_backup.csv"


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hash of a file if it exists, else return empty string."""
    if not file_path.exists():
        return ""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def create_backup(target_path: Path, backup_path: Path) -> Tuple[bool, str]:
    """
    Safely backup target file to backup_path before any write operations.
    Preserves existing initial backup if already present.
    Returns (success, original_sha256).
    """
    if not target_path.exists():
        return False, ""
    original_sha = compute_sha256(target_path)
    if not backup_path.exists():
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target_path, backup_path)
        return True, original_sha
    return True, compute_sha256(backup_path)


def clean_and_validate_dataset(
    df: pd.DataFrame,
    expected_assets: List[str]
) -> Tuple[bool, str, Dict]:
    """
    Rigorously validates the downloaded dataset before it is permitted to overwrite the active file.
    
    Validation criteria:
    - Must contain Date column and all expected asset columns
    - Date parsing must succeed for every row with zero invalid dates
    - Enforces strictly chronological order and deduplication
    - Rejects infinite, zero, or negative prices
    - Ensures non-zero return variance and positive semi-definite covariance (Cholesky ready)
    - Verifies sufficient historical observations (>= 252 trading sessions)
    """
    stats = {
        "assets": expected_assets,
        "start_date": "",
        "end_date": "",
        "trading_sessions": 0,
        "missing_values": 0,
        "duplicate_dates": 0,
        "invalid_prices": 0,
    }

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return False, "Downloaded data is empty or invalid.", stats

    # Verify Date column
    if "Date" not in df.columns:
        return False, "Dataset is missing required 'Date' column.", stats

    # Verify all expected asset columns are present
    missing_assets = [a for a in expected_assets if a not in df.columns]
    if missing_assets:
        return False, f"Dataset is missing required asset columns: {missing_assets}", stats

    df_clean = df.copy()

    # Parse and validate dates
    try:
        parsed_dates = pd.to_datetime(df_clean["Date"], errors="raise")
    except Exception as exc:
        return False, f"Failed to parse Date column: {exc}", stats

    if parsed_dates.isna().any():
        return False, "Date column contains invalid or unparseable dates.", stats

    df_clean["Date"] = parsed_dates

    # Check and handle duplicates
    dup_count = int(df_clean["Date"].duplicated().sum())
    stats["duplicate_dates"] = dup_count
    if dup_count > 0:
        df_clean = df_clean.drop_duplicates(subset=["Date"])

    # Strictly sort chronologically
    df_clean = df_clean.sort_values(by="Date").reset_index(drop=True)

    # Validate asset price columns
    total_missing = 0
    total_invalid = 0

    for asset in expected_assets:
        col = df_clean[asset]
        # Check numeric type
        try:
            numeric_col = pd.to_numeric(col, errors="raise")
        except Exception:
            return False, f"Asset '{asset}' contains non-numeric price data.", stats

        # Count NaN/missing values
        missing_count = int(numeric_col.isna().sum())
        total_missing += missing_count

        # Check finite and positive prices
        vals = numeric_col.to_numpy(dtype=np.float64)
        invalid_count = int((~np.isfinite(vals) | (vals <= 0.0)).sum())
        total_invalid += invalid_count
        if invalid_count > 0:
            return False, f"Asset '{asset}' contains {invalid_count} non-positive or non-finite price(s).", stats

        df_clean[asset] = vals

    stats["missing_values"] = total_missing
    stats["invalid_prices"] = total_invalid

    # Drop any rows containing missing asset values (real trading sessions only)
    if total_missing > 0:
        df_clean = df_clean.dropna(subset=expected_assets).reset_index(drop=True)

    # Minimum observations check (must have at least one full trading year)
    min_sessions = 252
    if len(df_clean) < min_sessions:
        return (
            False,
            f"Insufficient trading sessions ({len(df_clean)} found, at least {min_sessions} required).",
            stats
        )

    # Verify returns, variance, and Cholesky decomposition readiness
    asset_data = df_clean[expected_assets]
    daily_returns = (asset_data - asset_data.shift(1)) / asset_data.shift(1)
    daily_returns = daily_returns.dropna()

    if len(daily_returns) < 3 or not np.isfinite(daily_returns.to_numpy(dtype=np.float64)).all():
        return False, "Daily returns contain non-finite values.", stats

    # Check variance > 0 for all assets
    for asset in expected_assets:
        var = float(daily_returns[asset].var())
        if not np.isfinite(var) or var <= 0.0:
            return False, f"Asset '{asset}' has zero or invalid return variance.", stats

    # Check covariance matrix symmetry and positive semi-definiteness
    cov_mat = daily_returns.cov().to_numpy(dtype=np.float64)
    cov_sym = 0.5 * (cov_mat + cov_mat.T)
    try:
        min_eig = float(np.min(np.linalg.eigvalsh(cov_sym)))
        if not np.isfinite(min_eig) or min_eig < -1e-10:
            return False, "Covariance matrix is not positive semi-definite.", stats
        try:
            np.linalg.cholesky(cov_sym)
        except np.linalg.LinAlgError:
            np.linalg.cholesky(cov_sym + 1e-10 * np.eye(len(expected_assets)))
    except np.linalg.LinAlgError as exc:
        return False, f"Cholesky decomposition failed on return covariance: {exc}", stats

    # Format Date column back to YYYY-MM-DD
    df_clean["Date"] = df_clean["Date"].dt.strftime("%Y-%m-%d")

    # Update summary stats
    stats["start_date"] = df_clean["Date"].iloc[0]
    stats["end_date"] = df_clean["Date"].iloc[-1]
    stats["trading_sessions"] = len(df_clean)

    return True, "Dataset validated successfully.", stats


def fetch_nse_market_data(
    tickers: List[str],
    start_date: str,
    end_date: Optional[str]
) -> pd.DataFrame:
    """
    Downloads historical market data using yfinance with auto_adjust=True.
    Returns cleaned DataFrame with columns: ['Date', asset1, asset2, ...].
    """
    print(f"Downloading historical market data for {len(tickers)} tickers from Yahoo Finance...")
    print(f"Start date: {start_date}")
    print(f"End date:   {end_date if end_date else 'Current available date'}")
    print("Price field: Auto-adjusted Close (accounts for splits and dividends)")

    # yfinance auto_adjust=True accounts for splits and dividends in the 'Close' column
    raw_data = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=True
    )

    if raw_data.empty or "Close" not in raw_data:
        raise ValueError("No historical price data returned from Yahoo Finance.")

    close_df = raw_data["Close"].copy()

    # If single ticker, close_df is Series; convert to DataFrame
    if isinstance(close_df, pd.Series):
        close_df = close_df.to_frame(name=tickers[0])

    # Strip '.NS' suffix for clean column naming
    ticker_rename_map = {t: t.replace(".NS", "") for t in tickers}
    close_df = close_df.rename(columns=ticker_rename_map)

    # Reorder columns to match expected asset order
    expected_assets = [t.replace(".NS", "") for t in tickers]
    available_assets = [a for a in expected_assets if a in close_df.columns]
    if len(available_assets) != len(expected_assets):
        missing = set(expected_assets) - set(available_assets)
        raise ValueError(f"Failed to retrieve data for tickers: {missing}")

    close_df = close_df[expected_assets]

    # Convert DatetimeIndex to clean YYYY-MM-DD Date column
    dates = [d.strftime("%Y-%m-%d") for d in close_df.index]
    close_df.insert(0, "Date", dates)
    close_df = close_df.reset_index(drop=True)

    return close_df


def run_incremental_update(
    existing_file: Path,
    tickers: List[str],
    end_date: Optional[str]
) -> pd.DataFrame:
    """
    Performs an incremental update by fetching data starting from the day
    following the last recorded trading date in the existing CSV.
    """
    if not existing_file.exists():
        raise FileNotFoundError(f"Existing file '{existing_file}' not found for incremental update.")

    existing_df = pd.read_csv(existing_file)
    if "Date" not in existing_df.columns or existing_df.empty:
        raise ValueError(f"Existing file '{existing_file}' is invalid or missing 'Date' column.")

    latest_date_str = str(existing_df["Date"].max())
    latest_date = datetime.strptime(latest_date_str, "%Y-%m-%d").date()
    today_date = datetime.today().date()

    if latest_date >= today_date:
        print(f"Dataset is already up to date. Latest recorded session: {latest_date_str}.")
        return existing_df

    next_date_str = (latest_date + timedelta(days=1)).strftime("%Y-%m-%d")

    print(f"Incremental update mode:")
    print(f"Latest existing date: {latest_date_str}")
    print(f"Fetching updates from: {next_date_str}")

    try:
        new_data = fetch_nse_market_data(tickers, start_date=next_date_str, end_date=end_date)
    except Exception as exc:
        err_msg = str(exc)
        if "No historical price data" in err_msg or "start date cannot be after end date" in err_msg:
            print(f"No newer trading sessions found beyond {latest_date_str}. Dataset is up to date.")
            return existing_df
        raise

    if new_data.empty:
        print("Dataset is already up to date. No new trading sessions found.")
        return existing_df

    # Merge existing and new records
    merged_df = pd.concat([existing_df, new_data], ignore_index=True)
    merged_df = merged_df.drop_duplicates(subset=["Date"]).sort_values(by="Date").reset_index(drop=True)
    return merged_df


def print_validation_report(stats: Dict, status: str = "VALIDATED") -> None:
    """Prints the structured audit report matching project requirements."""
    report = [
        "",
        "NSE Historical Data Download",
        "----------------------------",
        "",
        "Assets:",
    ]
    for asset in stats.get("assets", []):
        report.append(asset)

    report.extend([
        "",
        "Start date:",
        stats.get("start_date", "N/A"),
        "",
        "End date:",
        stats.get("end_date", "N/A"),
        "",
        "Trading sessions:",
        str(stats.get("trading_sessions", 0)),
        "",
        "Missing values:",
        str(stats.get("missing_values", 0)),
        "",
        "Duplicate dates:",
        str(stats.get("duplicate_dates", 0)),
        "",
        "Invalid prices:",
        str(stats.get("invalid_prices", 0)),
        "",
        "Data source:",
        "Yahoo Finance via yfinance",
        "",
        "Status:",
        status,
        ""
    ])
    print("\n".join(report))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download, validate, and persist real historical NSE market data."
    )
    parser.add_argument(
        "--start",
        type=str,
        default=START_DATE,
        help=f"Historical start date (YYYY-MM-DD), default: {START_DATE}"
    )
    parser.add_argument(
        "--end",
        type=str,
        default=END_DATE,
        help="Historical end date (YYYY-MM-DD), default: current date"
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Incremental update mode: appends new trading days to existing CSV."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Target CSV file path, default: {DEFAULT_OUTPUT_PATH}"
    )
    parser.add_argument(
        "--backup",
        type=str,
        default=DEFAULT_BACKUP_PATH,
        help=f"Backup CSV file path, default: {DEFAULT_BACKUP_PATH}"
    )

    args = parser.parse_args()

    output_path = Path(args.output)
    backup_path = Path(args.backup)
    expected_assets = [t.replace(".NS", "") for t in TICKERS]

    # Step 1: Backup existing dataset before making any modifications
    if output_path.exists():
        backed_up, old_hash = create_backup(output_path, backup_path)
        if backed_up:
            print(f"Created backup at '{backup_path}'.")
            print(f"Existing dataset SHA-256: {old_hash}")
    else:
        print(f"Target '{output_path}' does not exist yet. No previous backup needed.")

    # Step 2: Download or update data
    try:
        if args.update and output_path.exists():
            df = run_incremental_update(output_path, TICKERS, args.end)
        else:
            df = fetch_nse_market_data(TICKERS, args.start, args.end)
    except Exception as exc:
        print(f"\n[ERROR] Failed to retrieve market data: {exc}", file=sys.stderr)
        print("Existing dataset remains untouched.", file=sys.stderr)
        sys.exit(1)

    # Step 3: Rigorous data cleaning and validation
    is_valid, val_msg, stats = clean_and_validate_dataset(df, expected_assets)

    if not is_valid:
        print(f"\n[ERROR] Dataset validation failed: {val_msg}", file=sys.stderr)
        print("Target file was NOT modified. Existing dataset remains untouched.", file=sys.stderr)
        print_validation_report(stats, status="FAILED")
        sys.exit(1)

    # Step 4: Persist validated dataset to CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Format prices to 2 decimal places as in the original dataset
    df.to_csv(output_path, index=False, float_format="%.2f")
    new_hash = compute_sha256(output_path)

    # Step 5: Output validation report
    print_validation_report(stats, status="VALIDATED")
    print(f"Successfully saved validated dataset to '{output_path}'.")
    print(f"New dataset SHA-256: {new_hash}")
    print(f"Backup preserved at: '{backup_path}'")


if __name__ == "__main__":
    main()
