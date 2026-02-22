import os
import sys
import logging
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_preprocessing import build_dataset, time_split, FEATURE_COLS
from src.model_training import train_and_evaluate
from src.backtesting import run_backtest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


DATA_DIR   = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ── CSV mapping ──────────────────────────────
CSV_FILES = {
    "KOTAKBANK":  DATA_DIR / "KOTAKBANK_minute.csv",
    "BAJAJFINSV": DATA_DIR / "BAJAJFINSV_minute.csv",
    "AXISBANK":   DATA_DIR / "AXISBANK_minute.csv",
}


def main():
    logger.info("═" * 55)
    logger.info("  NASDAQ ML Pipeline – Start")
    logger.info("═" * 55)

    # ── Check files ──────────────────────────
    missing = [p for p in CSV_FILES.values() if not p.exists()]
    if missing:
        logger.error(f"Missing CSV files: {missing}")
        logger.error("Place your CSV files in the data/ folder.")
        sys.exit(1)

    # ── Build dataset ────────────────────────
    logger.info("\n[1/4] Building dataset …")
    df = build_dataset(CSV_FILES)
    df.to_parquet(OUTPUT_DIR / "cleaned_dataset.parquet")
    logger.info(f"Dataset saved → {OUTPUT_DIR}/cleaned_dataset.parquet")

    # ── Split ────────────────────────────────
    logger.info("\n[2/4] Splitting data …")
    train_df, val_df, test_df = time_split(df)

    # Print class balance
    for name, split in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        pct = split["target"].mean() * 100
        logger.info(f"  {name:5s}: {len(split):>7,} rows | Buy label: {pct:.1f}%")

    # ── Train ────────────────────────────────
    logger.info("\n[3/4] Training models …")
    best_name, best_model, scaler, results = train_and_evaluate(train_df, val_df, test_df)

    # Print summary table
    logger.info("\n── Results Summary ──")
    header = f"{'Model':<22} {'Val F1':>8} {'Test F1':>8} {'Test Acc':>9} {'Test Prec':>10} {'Test Rec':>9}"
    logger.info(header)
    logger.info("─" * len(header))
    for name, res in results.items():
        v = res["val_metrics"]
        t = res["test_metrics"]
        logger.info(
            f"{name:<22} {v['f1']:>8.4f} {t['f1']:>8.4f} "
            f"{t['accuracy']:>9.4f} {t['precision']:>10.4f} {t['recall']:>9.4f}"
        )

    # ── Backtest ─────────────────────────────
    logger.info("\n[4/4] Running backtest on test set …")
    bt = run_backtest(test_df, best_model, scaler, FEATURE_COLS, output_dir=str(OUTPUT_DIR))

    if bt:
        logger.info(f"\n  Total P&L   : ${bt['total_return']:.2f}")
        logger.info(f"  Win Rate    : {bt['win_rate']:.1f}%")
        logger.info(f"  Max Drawdown: ${bt['max_drawdown']:.2f}")
        logger.info(f"  # Trades    : {bt['num_trades']}")

    logger.info("\n═" * 55)
    logger.info("  Training complete! Artifacts in /models, plots in /outputs")
    logger.info("═" * 55)
    logger.info("\nTo start the API server:")
    logger.info("  uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload")


if __name__ == "__main__":
    main()
