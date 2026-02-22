import numpy as np
import pandas as pd
import joblib
import os
import logging
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, classification_report)
from sklearn.utils.class_weight import compute_class_weight

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

from src.data_preprocessing import FEATURE_COLS

logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────

def evaluate(model, X, y, label="") -> dict:
    y_pred = model.predict(X)
    metrics = {
        "accuracy":  accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall":    recall_score(y, y_pred, zero_division=0),
        "f1":        f1_score(y, y_pred, zero_division=0),
    }
    logger.info(f"\n{'='*40}\n{label}\n{classification_report(y, y_pred)}")
    return metrics


# ─────────────────────────────────────────────
# MODEL DEFINITIONS
# ─────────────────────────────────────────────

def get_models(class_weights):
    models = {
        "logistic_regression": LogisticRegression(
            C=0.1,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=50,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    if XGB_AVAILABLE:
        scale_pos = class_weights[0] / (class_weights[1] + 1e-9)
        models["xgboost"] = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
        )

    return models


# ─────────────────────────────────────────────
# TRAINING PIPELINE
# ─────────────────────────────────────────────

def train_and_evaluate(train_df, val_df, test_df):
    """
    Train all models, pick best on val F1, evaluate on test set.
    Returns (best_model_name, best_model, scaler, all_results_dict)
    """
    X_train = train_df[FEATURE_COLS].values
    y_train = train_df["target"].values
    X_val   = val_df[FEATURE_COLS].values
    y_val   = val_df["target"].values
    X_test  = test_df[FEATURE_COLS].values
    y_test  = test_df["target"].values

    # Scale features (fit on train only)
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # Class weights
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = dict(zip(classes, weights))

    models = get_models(class_weights)

    all_results = {}
    best_name, best_model, best_f1 = None, None, -1

    for name, model in models.items():
        logger.info(f"\nTraining {name}...")

        # XGBoost early stopping
        if name == "xgboost":
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        else:
            model.fit(X_train, y_train)

        val_metrics  = evaluate(model, X_val,  y_val,  label=f"{name} – Validation")
        test_metrics = evaluate(model, X_test, y_test, label=f"{name} – Test")

        all_results[name] = {
            "model":        model,
            "val_metrics":  val_metrics,
            "test_metrics": test_metrics,
        }

        if val_metrics["f1"] > best_f1:
            best_f1    = val_metrics["f1"]
            best_name  = name
            best_model = model

    logger.info(f"\nBest model: {best_name} (val F1 = {best_f1:.4f})")

    # Save best model + scaler + feature list
    joblib.dump(best_model, MODEL_DIR / "best_model.pkl")
    joblib.dump(scaler,     MODEL_DIR / "scaler.pkl")
    joblib.dump(FEATURE_COLS, MODEL_DIR / "feature_cols.pkl")
    joblib.dump(best_name,  MODEL_DIR / "best_model_name.pkl")

    logger.info("Model artifacts saved to /models/")
    return best_name, best_model, scaler, all_results
