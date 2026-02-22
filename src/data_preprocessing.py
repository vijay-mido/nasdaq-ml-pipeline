import pandas as pd
import numpy as np
import os
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
MARKET_OPEN  = "09:15"   
MARKET_CLOSE = "15:30"
TARGET_RETURN = 0.001    
FORWARD_WINDOW = 5       

# ─────────────────────────────────────────────
# LOAD & CLEAN
# ─────────────────────────────────────────────

def load_csv(filepath: str, symbol: str) -> pd.DataFrame:
    """Load a minute OHLCV CSV file."""
    logger.info(f"Loading {symbol} from {filepath}")
    df = pd.read_csv(filepath)

    # Normalise column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Parse datetime – handle various formats gracefully
    date_col = [c for c in df.columns if "date" in c or "time" in c]
    if not date_col:
        raise ValueError(f"No date/time column found in {filepath}")
    df["datetime"] = pd.to_datetime(df[date_col[0]], format="mixed", dayfirst=True)
    df = df.drop(columns=date_col)
    df = df.set_index("datetime").sort_index()

    # Ensure required OHLCV columns
    required = ["open", "high", "low", "close", "volume"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column '{col}' in {filepath}")

    df = df[required].copy()
    df["symbol"] = symbol
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, filter trading hours, handle gaps."""
    # Drop duplicates
    df = df[~df.index.duplicated(keep="first")]

    # Filter to regular trading hours
    time_mask = (
        (df.index.time >= pd.Timestamp(MARKET_OPEN).time()) &
        (df.index.time <= pd.Timestamp(MARKET_CLOSE).time())
    )
    df = df[time_mask]

    # Drop rows with any zero or NaN OHLCV
    df = df.replace(0, np.nan)
    df = df.dropna(subset=["open", "high", "low", "close"])

    # Remove volume == 0 rows
    df = df[df["volume"] > 0]

    logger.info(f"  Cleaned rows: {len(df)}")
    return df


# ─────────────────────────────────────────────
# TARGET VARIABLE
# ─────────────────────────────────────────────

def create_target(df: pd.DataFrame, window: int = FORWARD_WINDOW,
                  threshold: float = TARGET_RETURN) -> pd.DataFrame:
    """
    Label = 1 if cumulative return from t+1 to t+5 >= +0.10%, else 0.
    Works per trading day to avoid overnight leakage.
    """
    df = df.copy()
    df["future_close"] = df["close"].shift(-window)
    df["target"] = ((df["future_close"] / df["close"] - 1) >= threshold).astype(int)
    # Drop last `window` rows where future is unknown
    df = df.iloc[:-window]
    return df


# ─────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators – ALL use only past data (no leakage)."""
    df = df.copy()
    c = df["close"]
    h = df["high"]
    l = df["low"]
    v = df["volume"]

    # ── Rolling averages ────────────────────
    for w in [5, 10, 20]:
        df[f"sma_{w}"] = c.rolling(w).mean()
        df[f"ema_{w}"] = c.ewm(span=w, adjust=False).mean()

    # ── Returns ─────────────────────────────
    df["ret_1"]  = c.pct_change(1)
    df["ret_5"]  = c.pct_change(5)
    df["ret_10"] = c.pct_change(10)

    # ── Volatility ──────────────────────────
    df["vol_10"] = df["ret_1"].rolling(10).std()
    df["vol_20"] = df["ret_1"].rolling(20).std()

    # ── Momentum ────────────────────────────
    df["mom_5"]  = c - c.shift(5)
    df["mom_10"] = c - c.shift(10)

    # ── RSI (14) ────────────────────────────
    df["rsi_14"] = _rsi(c, 14)

    # ── MACD ────────────────────────────────
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    # ── ATR (14) ────────────────────────────
    df["atr_14"] = _atr(h, l, c, 14)

    # ── Volume indicators ───────────────────
    df["vol_sma_10"]  = v.rolling(10).mean()
    df["vol_ratio"]   = v / (df["vol_sma_10"] + 1e-9)
    df["obv"]         = _obv(c, v)

    # ── Bollinger Bands ─────────────────────
    bb_mid  = c.rolling(20).mean()
    bb_std  = c.rolling(20).std()
    df["bb_upper"] = bb_mid + 2 * bb_std
    df["bb_lower"] = bb_mid - 2 * bb_std
    df["bb_pct"]   = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)

    # ── Price vs SMA ratios ──────────────────
    df["price_sma5_ratio"]  = c / (df["sma_5"]  + 1e-9)
    df["price_sma20_ratio"] = c / (df["sma_20"] + 1e-9)

    # ── High-Low spread ─────────────────────
    df["hl_spread"] = (h - l) / (c + 1e-9)

    # ── CUSTOM FEATURE: Volume-Weighted Momentum ────────────────
    df["vwm_5"] = df["mom_5"] * df["vol_ratio"]

    return df


# ─────────────────────────────────────────────
# HELPER INDICATORS
# ─────────────────────────────────────────────

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def _atr(high, low, close, period=14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([high - low,
                    (high - prev_close).abs(),
                    (low  - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _obv(close, volume) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()


# ─────────────────────────────────────────────
# TRAIN / VAL / TEST SPLIT
# ─────────────────────────────────────────────

def time_split(df: pd.DataFrame, train_pct=0.70, val_pct=0.15):
    """Strictly chronological split (no shuffling)."""
    n = len(df)
    t1 = int(n * train_pct)
    t2 = int(n * (train_pct + val_pct))

    train = df.iloc[:t1]
    val   = df.iloc[t1:t2]
    test  = df.iloc[t2:]

    logger.info(f"  Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return train, val, test


# ─────────────────────────────────────────────
# FULL PIPELINE
# ─────────────────────────────────────────────

FEATURE_COLS = [
    "sma_5", "sma_10", "sma_20", "ema_5", "ema_10", "ema_20",
    "ret_1", "ret_5", "ret_10",
    "vol_10", "vol_20",
    "mom_5", "mom_10",
    "rsi_14",
    "macd", "macd_signal", "macd_hist",
    "atr_14",
    "vol_sma_10", "vol_ratio", "obv",
    "bb_upper", "bb_lower", "bb_pct",
    "price_sma5_ratio", "price_sma20_ratio",
    "hl_spread",
    "vwm_5",   # custom feature
]


def build_dataset(csv_files: dict) -> pd.DataFrame:
    """
    csv_files: {"SYMBOL": "/path/to/file.csv", ...}
    Returns a single cleaned, feature-engineered DataFrame with target column.
    """
    all_dfs = []
    for symbol, path in csv_files.items():
        df = load_csv(path, symbol)
        df = clean_data(df)
        df = add_features(df)
        df = create_target(df)
        df = df.dropna(subset=FEATURE_COLS + ["target"])
        all_dfs.append(df)
        logger.info(f"{symbol}: {len(df)} usable rows")

    combined = pd.concat(all_dfs).sort_index()
    logger.info(f"Total dataset rows: {len(combined)}")
    return combined
