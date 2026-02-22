import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

TRANSACTION_COST = 0.003   # $0.003 per share
SLIPPAGE         = 0.0005  # 0.05%
HOLD_MINUTES     = 5


def run_backtest(test_df: pd.DataFrame, model, scaler, feature_cols: list,
                 output_dir: str = ".") -> dict:
    """
    When model predicts Buy (1): buy at next-minute open with slippage, sell 5 min later.
    Returns performance metrics and saves equity curve plot.
    """
    df = test_df.copy().reset_index()
    X  = scaler.transform(df[feature_cols].values)

    predictions = model.predict(X)
    try:
        probas = model.predict_proba(X)[:, 1]
    except AttributeError:
        probas = predictions.astype(float)

    df["prediction"]  = predictions
    df["confidence"]  = probas

    trades     = []
    cum_pnl    = 0.0
    equity     = [0.0]
    timestamps = [df["datetime"].iloc[0] if "datetime" in df.columns else df.index[0]]

    for i in range(len(df) - HOLD_MINUTES - 1):
        if df["prediction"].iloc[i] == 1:
            # Buy at next candle open with slippage
            buy_price = df["open"].iloc[i + 1] * (1 + SLIPPAGE)
            sell_idx  = i + 1 + HOLD_MINUTES
            if sell_idx >= len(df):
                continue
            # Sell at open of candle after hold period with slippage
            sell_price = df["open"].iloc[sell_idx] * (1 - SLIPPAGE)

            pnl = sell_price - buy_price - TRANSACTION_COST

            trades.append({
                "entry_time":  df.iloc[i + 1].get("datetime", i + 1),
                "exit_time":   df.iloc[sell_idx].get("datetime", sell_idx),
                "buy_price":   buy_price,
                "sell_price":  sell_price,
                "pnl":         pnl,
                "win":         int(pnl > 0),
                "confidence":  df["confidence"].iloc[i],
            })
            cum_pnl += pnl
            equity.append(cum_pnl)
            ts_col = "datetime" if "datetime" in df.columns else df.index.name or "index"
            timestamps.append(df["datetime"].iloc[sell_idx] if "datetime" in df.columns else sell_idx)

    if not trades:
        logger.warning("No trades generated!")
        return {}

    trades_df = pd.DataFrame(trades)

    # ── Metrics ──────────────────────────────
    total_return  = trades_df["pnl"].sum()
    win_rate      = trades_df["win"].mean() * 100
    max_drawdown  = _max_drawdown(equity)

    logger.info(f"\n{'='*40}")
    logger.info(f"Backtest Results ({len(trades)} trades)")
    logger.info(f"  Total P&L    : ${total_return:.2f}")
    logger.info(f"  Win Rate     : {win_rate:.1f}%")
    logger.info(f"  Max Drawdown : ${max_drawdown:.2f}")
    logger.info(f"{'='*40}")

    # ── Equity curve ─────────────────────────
    _plot_equity(equity, timestamps, output_dir)
    trades_df.to_csv(Path(output_dir) / "trades.csv", index=False)

    return {
        "total_return":  total_return,
        "win_rate":      win_rate,
        "max_drawdown":  max_drawdown,
        "num_trades":    len(trades),
        "trades_df":     trades_df,
    }


def _max_drawdown(equity: list) -> float:
    equity_arr = np.array(equity)
    running_max = np.maximum.accumulate(equity_arr)
    drawdown = equity_arr - running_max
    return float(drawdown.min())


def _plot_equity(equity: list, timestamps, output_dir: str):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(equity, color="#2563EB", linewidth=1.5, label="Cumulative P&L")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.fill_between(range(len(equity)), equity, 0,
                    where=[e >= 0 for e in equity],
                    alpha=0.15, color="#22c55e", label="Profit")
    ax.fill_between(range(len(equity)), equity, 0,
                    where=[e < 0 for e in equity],
                    alpha=0.15, color="#ef4444", label="Loss")
    ax.set_title("Equity Curve – Cumulative P&L", fontsize=14, fontweight="bold")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative P&L ($)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = Path(output_dir) / "equity_curve.png"
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info(f"Equity curve saved to {path}")
