"""Validate exported ICU LOS model artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.inference import ICULOSPredictor, find_model_dir

model_dir = find_model_dir(ROOT)
print("Model directory:", model_dir)

predictor = ICULOSPredictor(model_dir)
print("Model loaded.")
print("Categorical features:", len(predictor.categorical_features))
print("Numeric features:", len(predictor.numeric_features))

sample = predictor.default_payload()
result = predictor.predict(sample)
print(json.dumps(result, indent=2))
