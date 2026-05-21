"""Portable inference layer for the ICU length-of-stay prediction app.

The deployed app uses trained artifacts only. It does not query BigQuery and it
contains no raw MIMIC-IV data.
"""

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
    """Column-wise quantile clipping used by the training pipeline."""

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
# Register this class before loading the sklearn pipeline.
main_module = sys.modules.get("__main__")
if main_module is not None:
    setattr(main_module, "QuantileClipper", QuantileClipper)


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _first_existing(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


class ICULOSPredictor:
    """Inference wrapper for the exported ICU LOS model and metadata."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir).resolve()
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        self.metadata_path = _first_existing([
            self.model_dir / "icu_los_model_metadata.json",
            self.model_dir / "model_metadata.json",
        ])
        if self.metadata_path is None:
            raise FileNotFoundError(
                f"Missing model metadata in {self.model_dir}. Expected icu_los_model_metadata.json."
            )

        self.schema_path = _first_existing([
            self.model_dir / "icu_los_feature_schema.json",
            self.model_dir / "feature_schema.json",
        ])

        self.metadata = _read_json(self.metadata_path)
        self.schema = _read_json(self.schema_path) if self.schema_path else self._schema_from_metadata()

        model_path = self._resolve_model_path()
        self.model = joblib.load(model_path)

        self.feature_cols: List[str] = list(self.schema.get("feature_cols", []))
        self.numeric_features: List[str] = list(self.schema.get("numeric_features", []))
        self.categorical_features: List[str] = list(self.schema.get("categorical_features", []))

        if not self.feature_cols:
            self.feature_cols = self.categorical_features + self.numeric_features

        if not self.feature_cols:
            raise ValueError("Feature schema is empty. Export icu_los_feature_schema.json from the notebook.")

        self.numeric_defaults: Dict[str, Any] = dict(self.schema.get("numeric_defaults", {}))
        self.categorical_defaults: Dict[str, Any] = dict(self.schema.get("categorical_defaults", {}))
        self.log_lower = float(self.schema.get("log_prediction_clip_lower", self.metadata.get("log_prediction_clip_lower", -1e9)))
        self.log_upper = float(self.schema.get("log_prediction_clip_upper", self.metadata.get("log_prediction_clip_upper", 1e9)))

        self.long_stay_models: Dict[str, Any] = self._load_long_stay_models()

    def _schema_from_metadata(self) -> Dict[str, Any]:
        return {
            "feature_cols": self.metadata.get("feature_cols", []),
            "numeric_features": self.metadata.get("numeric_features", []),
            "categorical_features": self.metadata.get("categorical_features", []),
            "numeric_defaults": self.metadata.get("numeric_defaults", {}),
            "categorical_defaults": self.metadata.get("categorical_defaults", {}),
            "log_prediction_clip_lower": self.metadata.get("log_prediction_clip_lower", -1e9),
            "log_prediction_clip_upper": self.metadata.get("log_prediction_clip_upper", 1e9),
        }

    def _resolve_model_path(self) -> Path:
        rel = self.metadata.get("regression_model_path") or self.metadata.get("best_model_path")
        candidates: List[Path] = []
        if rel:
            rel_path = Path(rel)
            candidates.append(rel_path if rel_path.is_absolute() else self.model_dir.parent / rel_path)
            candidates.append(self.model_dir / rel_path.name)
        candidates.extend([
            self.model_dir / "icu_los_best_model.joblib",
            self.model_dir / "best_model.joblib",
        ])
        model_path = _first_existing(candidates)
        if model_path is None:
            raise FileNotFoundError(
                f"Missing model artifact in {self.model_dir}. Expected icu_los_best_model.joblib."
            )
        return model_path

    def _load_long_stay_models(self) -> Dict[str, Any]:
        models: Dict[str, Any] = {}
        mapping = self.metadata.get("long_stay_model_paths", {}) or {}
        for label, rel in mapping.items():
            path = Path(rel)
            candidates = [path if path.is_absolute() else self.model_dir.parent / path, self.model_dir / path.name]
            existing = _first_existing(candidates)
            if existing is not None:
                models[str(label)] = joblib.load(existing)

        conventional = {
            "los_gt_7d": "long_stay_classifier_7d.joblib",
            "los_gt_14d": "long_stay_classifier_14d.joblib",
            "los_gt_21d": "long_stay_classifier_21d.joblib",
        }
        for label, filename in conventional.items():
            if label not in models:
                path = self.model_dir / filename
                if path.exists():
                    models[label] = joblib.load(path)
        return models

    def default_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        for feature in self.categorical_features:
            payload[feature] = self.categorical_defaults.get(feature, "Unknown")
        for feature in self.numeric_features:
            payload[feature] = float(self.numeric_defaults.get(feature, 0.0))
        return payload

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

        for feature in self.categorical_features:
            value = row.get(feature, self.categorical_defaults.get(feature, "Unknown"))
            row[feature] = "Unknown" if value is None else str(value)

        for feature in self.numeric_features:
            default = float(self.numeric_defaults.get(feature, 0.0))
            try:
                value = float(row.get(feature, default))
                if not math.isfinite(value):
                    value = default
            except Exception:
                value = default
            row[feature] = value

        return pd.DataFrame([row], columns=self.feature_cols)

    def _long_stay_risks(self, X: pd.DataFrame) -> Dict[str, Optional[float]]:
        risks: Dict[str, Optional[float]] = {}
        for label, classifier in self.long_stay_models.items():
            try:
                if hasattr(classifier, "predict_proba"):
                    probability = float(classifier.predict_proba(X)[0, 1])
                else:
                    score = float(classifier.predict(X)[0])
                    probability = 1.0 / (1.0 + math.exp(-score))
                risks[label] = round(probability, 4)
            except Exception:
                risks[label] = None
        return risks

    def _global_interval(self, pred_days: float) -> Optional[List[float]]:
        summaries = self.metadata.get("interval_summary") or self.metadata.get("empirical_interval_summary") or []
        if not summaries:
            return None
        row = summaries[0]
        low_resid = row.get("residual_p05_days", row.get("global_residual_p05_days"))
        high_resid = row.get("residual_p95_days", row.get("global_residual_p95_days"))
        if low_resid is None or high_resid is None:
            return None
        low = max(pred_days + float(low_resid), 0.0)
        high = max(pred_days + float(high_resid), 0.0)
        return [round(low, 2), round(high, 2)]

    def predict(self, payload: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        X = self.make_dataframe(payload)
        pred_log = float(self.model.predict(X)[0])
        pred_log = float(np.clip(pred_log, self.log_lower, self.log_upper))
        pred_days = float(max(np.expm1(pred_log), 0.0))

        return {
            "predicted_icu_los_days": round(pred_days, 2),
            "predicted_icu_los_hours": round(pred_days * 24.0, 1),
            "best_model": self.metadata.get("best_model_name", self.metadata.get("model_name", "ICU LOS model")),
            "long_stay_risk_probabilities": self._long_stay_risks(X),
            "approx_global_90pct_interval_days": self._global_interval(pred_days),
            "reliability_note": self.metadata.get(
                "model_reliability_note",
                "Predictions are most reliable for short-to-moderate ICU stays and may underpredict prolonged admissions.",
            ),
        }

    def predict_json(self, json_text: str) -> Dict[str, Any]:
        payload = json.loads(json_text) if json_text.strip() else {}
        return self.predict(payload)


def find_model_dir(root: str | Path) -> Path:
    root = Path(root).resolve()
    candidates = [root / "model", root / "models"]
    for candidate in candidates:
        if (candidate / "icu_los_best_model.joblib").exists() or (candidate / "best_model.joblib").exists():
            return candidate
    return root / "model"
