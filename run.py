"""
MLOps Batch Job - OHLCV Signal Pipeline
Primetrade.ai - Task 0 Technical Assessment
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ─────────────────────────────────────────
#  Argument Parser
# ─────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="MLOps Signal Pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    return parser.parse_args()


# ─────────────────────────────────────────
#  Logger Setup
# ─────────────────────────────────────────
def setup_logger(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)

    # Console handler (stdout)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ─────────────────────────────────────────
#  Config Loader + Validator
# ─────────────────────────────────────────
def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Load and validate YAML config. Required fields: seed, window, version."""
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError("Config file is empty or invalid YAML.")

    required_fields = {"seed": int, "window": int, "version": str}
    for field, expected_type in required_fields.items():
        if field not in config:
            raise KeyError(f"Missing required config field: '{field}'")
        if not isinstance(config[field], expected_type):
            raise TypeError(
                f"Config field '{field}' must be {expected_type.__name__}, "
                f"got {type(config[field]).__name__}"
            )

    if config["window"] < 1:
        raise ValueError(f"'window' must be >= 1, got {config['window']}")

    logger.info(
        f"Config loaded and validated | "
        f"version={config['version']} | seed={config['seed']} | window={config['window']}"
    )
    return config


# ─────────────────────────────────────────
#  Dataset Loader + Validator
# ─────────────────────────────────────────
def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load CSV and validate: file exists, readable, non-empty, has 'close' column."""
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Failed to parse CSV file: {e}")

    if df.empty:
        raise ValueError("Input CSV is empty (zero rows).")

    if "close" not in df.columns:
        raise KeyError(
            f"Required column 'close' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Ensure close is numeric
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    nan_count = df["close"].isna().sum()
    if nan_count > 0:
        logger.warning(f"{nan_count} non-numeric values found in 'close' column — treated as NaN.")

    logger.info(f"Dataset loaded | rows={len(df)} | columns={list(df.columns)}")
    return df


# ─────────────────────────────────────────
#  Rolling Mean
# ─────────────────────────────────────────
def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    """
    Compute rolling mean on 'close' with the given window.
    Strategy: Allow NaN for first (window-1) rows — these rows are excluded from signal.
    min_periods=window ensures strict window requirement.
    """
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()

    nan_rows = df["rolling_mean"].isna().sum()
    logger.info(
        f"Rolling mean computed | window={window} | "
        f"NaN rows (first {window-1} excluded from signal)={nan_rows}"
    )
    return df


# ─────────────────────────────────────────
#  Signal Generation
# ─────────────────────────────────────────
def generate_signal(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    signal = 1 if close > rolling_mean, else 0.
    Rows where rolling_mean is NaN are excluded (signal = NaN, then dropped for metric).
    """
    df = df.copy()
    df["signal"] = np.where(
        df["rolling_mean"].isna(),
        np.nan,
        np.where(df["close"] > df["rolling_mean"], 1, 0)
    )

    valid_signals = df["signal"].dropna()
    signal_rate = float(valid_signals.mean())

    logger.info(
        f"Signal generated | valid_rows={len(valid_signals)} | "
        f"signal_1_count={int(valid_signals.sum())} | "
        f"signal_0_count={int((valid_signals == 0).sum())} | "
        f"signal_rate={signal_rate:.4f}"
    )
    return df, signal_rate


# ─────────────────────────────────────────
#  Metrics Writer
# ─────────────────────────────────────────
def write_metrics(output_path: str, payload: dict, logger: logging.Logger):
    """Write metrics dict as JSON to output file. Always write, even on error."""
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Metrics written to: {output_path}")


# ─────────────────────────────────────────
#  Main Entry Point
# ─────────────────────────────────────────
def main():
    args = parse_args()
    logger = setup_logger(args.log_file)

    start_time = time.time()
    logger.info("=" * 60)
    logger.info("MLOps Signal Pipeline — Job Started")
    logger.info(f"Input: {args.input} | Config: {args.config} | Output: {args.output}")
    logger.info("=" * 60)

    # Default error payload (written if anything fails)
    version = "unknown"

    try:
        # Step 1: Load + validate config
        config = load_config(args.config, logger)
        version = config["version"]
        seed    = config["seed"]
        window  = config["window"]

        # Set seed for reproducibility
        np.random.seed(seed)
        logger.info(f"Random seed set: {seed}")

        # Step 2: Load + validate dataset
        df = load_dataset(args.input, logger)

        # Step 3: Rolling mean
        df = compute_rolling_mean(df, window, logger)

        # Step 4: Signal generation
        df, signal_rate = generate_signal(df, logger)

        # Step 5: Metrics + timing
        latency_ms = int((time.time() - start_time) * 1000)
        rows_processed = len(df)

        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          round(signal_rate, 4),
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success"
        }

        write_metrics(args.output, metrics, logger)

        logger.info("-" * 60)
        logger.info(f"Job completed successfully")
        logger.info(f"rows_processed={rows_processed} | signal_rate={signal_rate:.4f} | latency_ms={latency_ms}")
        logger.info("=" * 60)

        # Print final metrics to stdout (required by Docker spec)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        latency_ms = int((time.time() - start_time) * 1000)
        logger.error(f"Pipeline failed: {type(e).__name__}: {e}", exc_info=True)

        error_payload = {
            "version":       version,
            "status":        "error",
            "error_message": f"{type(e).__name__}: {e}"
        }

        try:
            write_metrics(args.output, error_payload, logger)
        except Exception as write_err:
            logger.error(f"Could not write error metrics: {write_err}")

        logger.info("=" * 60)
        print(json.dumps(error_payload, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
