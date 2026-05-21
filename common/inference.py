from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Column-wise quantile clipping used by the notebook preprocessing pipeline.

    This class must be importable at inference time because the exported sklearn
    Pipeline contains it. The training notebook originally defined this class in
    the notebook runtime, so deployed apps must provide the same class before
    loading the joblib artifact.
    """

    def __init__(self, lower_quantile: float = 0.005, upper_quantile: float = 0.995):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: Any, y: Any = None) -> "QuantileClipper":
        X_arr = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(X_arr, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(X_arr, self.upper_quantile, axis=0)
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> np.ndarray:
        if input_features is None:
            if hasattr(self, "feature_names_in_"):
                input_features = list(self.feature_names_in_)
            else:
                return np.array([], dtype=object)
        return np.asarray(input_features, dtype=object)


# Joblib/pickle may look for notebook-defined classes under __main__.
# Register the class there before loading the model artifact.
setattr(sys.modules.get("__main__"), "QuantileClipper", QuantileClipper)


class ICULOSPredictor:
    """Portable inference wrapper for the ICU length-of-stay model."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.schema_path = self.model_dir / "icu_los_feature_schema.json"
        self.metadata_path = self.model_dir / "icu_los_model_metadata.json"

        if not self.schema_path.exists():
            raise FileNotFoundError(f"Missing feature schema: {self.schema_path}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Missing model metadata: {self.metadata_path}")

        self.schema = json.loads(self.schema_path.read_text(encoding="utf-8"))
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

        model_rel = self.metadata.get("regression_model_path", "model/icu_los_best_model.joblib")
        model_path = self._resolve_path(model_rel)
        if not model_path.exists():
            # Some exports store only the file in model/.
            alt_path = self.model_dir / "icu_los_best_model.joblib"
            if alt_path.exists():
                model_path = alt_path
            else:
                raise FileNotFoundError(f"Missing model artifact: {model_path}")

        self.model = joblib.load(model_path)

        self.long_stay_models: Dict[str, Any] = {}
        for label, rel_path in self.metadata.get("long_stay_model_paths", {}).items():
            path = self._resolve_path(rel_path)
            if not path.exists():
                path = self.model_dir / Path(rel_path).name
            if path.exists():
                self.long_stay_models[str(label)] = joblib.load(path)

        self.feature_cols: List[str] = list(self.schema.get("feature_cols", []))
        self.numeric_features: List[str] = list(self.schema.get("numeric_features", []))
        self.categorical_features: List[str] = list(self.schema.get("categorical_features", []))
        self.numeric_defaults: Dict[str, Any] = dict(self.schema.get("numeric_defaults", {}))
        self.categorical_defaults: Dict[str, Any] = dict(self.schema.get("categorical_defaults", {}))
        self.log_lower = float(self.schema.get("log_prediction_clip_lower", -1e9))
        self.log_upper = float(self.schema.get("log_prediction_clip_upper", 1e9))

    def _resolve_path(self, rel_or_abs: str | Path) -> Path:
        path = Path(rel_or_abs)
        if path.is_absolute():
            return path
        return self.model_dir.parent / path

    def default_payload(self) -> Dict[str, Any]:
        row: Dict[str, Any] = {}
        for col in self.categorical_features:
            row[col] = self.categorical_defaults.get(col, "Unknown")
        for col in self.numeric_features:
            row[col] = float(self.numeric_defaults.get(col, 0.0))
        return row

    def expected_input_schema(self) -> Dict[str, List[str]]:
        return {
            "categorical_features": self.categorical_features,
            "numeric_features": self.numeric_features,
            "feature_cols": self.feature_cols,
        }

    def make_dataframe(self, payload: Optional[Mapping[str, Any]] = None) -> pd.DataFrame:
        row = self.default_payload()
        if payload:
            for key, value in payload.items():
                if key in row:
                    row[key] = value

        for col in self.categorical_features:
            row[col] = "Unknown" if row.get(col) is None else str(row.get(col))
        for col in self.numeric_features:
            try:
                val = float(row.get(col, self.numeric_defaults.get(col, 0.0)))
                if not math.isfinite(val):
                    val = float(self.numeric_defaults.get(col, 0.0))
                row[col] = val
            except Exception:
                row[col] = float(self.numeric_defaults.get(col, 0.0))

        return pd.DataFrame([row], columns=self.feature_cols)

    def predict(self, payload: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        X = self.make_dataframe(payload)
        pred_log = float(self.model.predict(X)[0])
        pred_log = float(np.clip(pred_log, self.log_lower, self.log_upper))
        pred_days = float(max(np.expm1(pred_log), 0.0))

        risks: Dict[str, Any] = {}
        for label, clf in self.long_stay_models.items():
            try:
                risks[label] = round(float(clf.predict_proba(X)[0, 1]), 4)
            except Exception as exc:
                risks[label] = f"unavailable: {type(exc).__name__}: {exc}"

        return {
            "predicted_icu_los_days": round(pred_days, 2),
            "predicted_icu_los_hours": round(pred_days * 24.0, 1),
            "best_model": self.metadata.get("best_model_name"),
            "long_stay_risk_probabilities": risks,
            "approx_global_90pct_interval_days": self._global_interval(pred_days),
            "reliability_note": self.metadata.get("model_reliability_note"),
        }

    def _global_interval(self, pred_days: float) -> Optional[List[float]]:
        summaries = self.metadata.get("interval_summary", [])
        if not summaries:
            return None
        first = summaries[0]
        low_resid = first.get("residual_p05_days", first.get("global_residual_p05_days"))
        high_resid = first.get("residual_p95_days", first.get("global_residual_p95_days"))
        if low_resid is None or high_resid is None:
            return None
        low = max(pred_days + float(low_resid), 0.0)
        high = max(pred_days + float(high_resid), 0.0)
        return [round(low, 2), round(high, 2)]

    def predict_json(self, json_text: str) -> Dict[str, Any]:
        payload = json.loads(json_text) if json_text.strip() else {}
        return self.predict(payload)
