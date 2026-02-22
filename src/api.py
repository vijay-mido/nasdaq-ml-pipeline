from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from typing import List

# Local import (works when server is started from project root)
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data_preprocessing import add_features, FEATURE_COLS

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

MODEL_DIR = Path("models")

# ─────────────────────────────────────────────
# Load artifacts at startup
# ─────────────────────────────────────────────
try:
    model      = joblib.load(MODEL_DIR / "best_model.pkl")
    scaler     = joblib.load(MODEL_DIR / "scaler.pkl")
    feat_cols  = joblib.load(MODEL_DIR / "feature_cols.pkl")
    model_name = joblib.load(MODEL_DIR / "best_model_name.pkl")
    logger.info(f"Loaded model: {model_name}")
except FileNotFoundError as e:
    logger.error(f"Model artifacts not found: {e}. Run train.py first.")
    model = scaler = feat_cols = None
    model_name = "not_loaded"

# ─────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────

class Candle(BaseModel):
    date:   str   = Field(..., example="02-02-2015 09:15")
    open:   float = Field(..., example=131.9)
    high:   float = Field(..., example=131.9)
    low:    float = Field(..., example=131.0)
    close:  float = Field(..., example=131.2)
    volume: float = Field(..., example=106120)

class PredictRequest(BaseModel):
    candles: List[Candle] = Field(..., description="Last 20+ one-minute OHLCV candles, most recent last")
class PredictResponse(BaseModel):
    signal:     str   # "Buy" | "Flat"
    confidence: float # probability of Buy [0, 1]
    model_used: str

# ─────────────────────────────────────────────
# App
# ─────────────────────────────────────────────

app = FastAPI(
    title="Stock Signal API",
    description="Binary Buy/Flat prediction from last 20 one-minute OHLCV candles",
    version="1.0.0",
)

@app.get("/health")
def health():
    return {"status": "ok", "model": model_name}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

    if len(request.candles) < 20:
        raise HTTPException(status_code=422, detail="Need at least 20 candles.")

    # Build DataFrame
    records = [c.dict() for c in request.candles]
    df = pd.DataFrame(records)
    df["datetime"] = pd.to_datetime(df["date"], format="mixed", dayfirst=True)
    df = df.drop(columns=["date"])
    df = df.set_index("datetime").sort_index()

    # Feature engineering
    df = add_features(df)
    df = df.dropna(subset=feat_cols)

    if len(df) == 0:
        raise HTTPException(status_code=422, detail="Not enough valid candles after feature calculation.")

    # Use the LAST row for prediction
    X = scaler.transform(df[feat_cols].iloc[[-1]].values)

    pred = int(model.predict(X)[0])
    try:
        conf = float(model.predict_proba(X)[0][1])
    except AttributeError:
        conf = float(pred)

    signal = "Buy" if pred == 1 else "Flat"
    return PredictResponse(signal=signal, confidence=round(conf, 4), model_used=model_name)


# Run directly: uvicorn src.api:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=False)
