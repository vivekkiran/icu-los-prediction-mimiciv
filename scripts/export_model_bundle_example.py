"""Reference exporter for notebook-trained ICU LOS artifacts.

Run this from the notebook after the variables below exist:
    best_model, best_model_name, categorical_features, numeric_features,
    feature_cols, LOG_PRED_LOWER, LOG_PRED_UPPER, df_results
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(best_model, MODEL_DIR / "icu_los_best_model.joblib")

numeric_defaults = {
    col: float(np.nanmedian(X_train[col])) if col in X_train.columns else 0.0
    for col in numeric_features
}
categorical_defaults = {
    col: str(X_train[col].mode(dropna=True).iloc[0]) if col in X_train.columns and not X_train[col].mode(dropna=True).empty else "Unknown"
    for col in categorical_features
}

schema = {
    "feature_cols": feature_cols,
    "categorical_features": categorical_features,
    "numeric_features": numeric_features,
    "categorical_defaults": categorical_defaults,
    "numeric_defaults": numeric_defaults,
    "log_prediction_clip_lower": float(LOG_PRED_LOWER),
    "log_prediction_clip_upper": float(LOG_PRED_UPPER),
}

metadata = {
    "project": "Prediction of ICU Length of Stay Using MIMIC-IV",
    "best_model_name": best_model_name,
    "regression_model_path": "model/icu_los_best_model.joblib",
    "target_trained": "log_icu_los_days",
    "target_interpreted": "icu_los_days",
    "prediction_window": "First 24 hours after ICU admission",
    "metrics": df_results.to_dict(orient="records"),
    "model_reliability_note": "Predictions are most reliable for short-to-moderate ICU stays and may underpredict prolonged admissions.",
}

(MODEL_DIR / "icu_los_feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
(MODEL_DIR / "icu_los_model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print("Exported deployment model bundle to", MODEL_DIR.resolve())
