from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Supplementary

import joblib
import numpy as np
import pandas as pd


class ICULOSPredictor:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.schema_path = self.model_dir / "icu_los_feature_schema.json"
        self.metadata_path = self.model_dir / "icu_los_model_metadata.json"

        self.schema = json.loads(self.schema_path.read_text(encoding="utf-8"))
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

        model_rel = self.metadata.get("regression_model_path", "model/icu_los_best_model.joblib")
        model_path = self._resolve_path(model_rel)
        self.model = joblib.load(model_path)

        self.long_stay_models = {}
        for label, rel_path in self.metadata.get("long_stay_model_paths", {}).items():
            path = self._resolve_path(rel_path)
            if path.exists():
                self.long_stay_models[label] = joblib.load(path)

        self.feature_cols = list(self.schema["feature_cols"])
        self.numeric_defaults = dict(self.schema.get("numeric_defaults", {}))
        self.categorical_defaults = dict(self.schema.get("categorical_defaults", {}))
        self.log_lower = float(self.schema.get("log_prediction_clip_lower", -1e9))
        self.log_upper = float(self.schema.get("log_prediction_clip_upper", 1e9))

    def _resolve_path(self, rel_or_abs: str | Path) -> Path:
        path = Path(rel_or_abs)
        if path.is_absolute():
            return path
        return self.model_dir.parent / path

    def default_payload(self) -> Dict[str, Any]:
        row: Dict[str, Any] = {}
        for col in self.schema.get("categorical_features", []):
            row[col] = self.categorical_defaults.get(col, "Unknown")
        for col in self.schema.get("numeric_features", []):
            row[col] = float(self.numeric_defaults.get(col, 0.0))
        return row

    def make_dataframe(self, payload: Supplementary[Dict[str, Any]] = None) -> pd.DataFrame:
        row = self.default_payload()
        if payload:
            for key, value in payload.items():
                if key in row:
                    row[key] = value
        return pd.DataFrame([row], columns=self.feature_cols)

    def predict(self, payload: Supplementary[Dict[str, Any]] = None) -> Dict[str, Any]:
        X = self.make_dataframe(payload)
        pred_log = float(self.model.predict(X)[0])
        pred_log = float(np.clip(pred_log, self.log_lower, self.log_upper))
        pred_days = float(max(np.expm1(pred_log), 0.0))

        risk_outputs: Dict[str, Any] = {}
        for label, clf in self.long_stay_models.items():
            try:
                risk_outputs[label] = round(float(clf.predict_proba(X)[0, 1]), 4)
            except Exception as exc:
                risk_outputs[label] = f"unavailable: {type(exc).__name__}: {exc}"

        interval = self._global_interval(pred_days)
        return {
            "predicted_icu_los_days": round(pred_days, 2),
            "best_model": self.metadata.get("best_model_name"),
            "long_stay_risk_probabilities": risk_outputs,
            "approx_global_90pct_interval_days": interval,
            "reliability_note": self.metadata.get("model_reliability_note"),
        }

    def _global_interval(self, pred_days: float):
        summaries = self.metadata.get("interval_summary", [])
        if not summaries:
            return None
        first = summaries[0]
        low_resid = first.get("residual_p05_days", first.get("global_residual_p05_days", None))
        high_resid = first.get("residual_p95_days", first.get("global_residual_p95_days", None))
        if low_resid is None or high_resid is None:
            return None
        low = max(pred_days + float(low_resid), 0.0)
        high = max(pred_days + float(high_resid), 0.0)
        return [round(low, 2), round(high, 2)]

    def predict_json(self, json_text: str) -> Dict[str, Any]:
        payload = json.loads(json_text) if json_text.strip() else {}
        return self.predict(payload)
