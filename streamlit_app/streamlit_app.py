from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.inference import ICULOSPredictor

st.set_page_config(page_title="ICU LOS Prediction", page_icon="🏥", layout="wide")

@st.cache_resource
def load_predictor():
    return ICULOSPredictor(ROOT / "model")

predictor = load_predictor()
schema = predictor.schema

st.title("🏥 ICU Length-of-Stay Prediction")
st.caption("Portable deployment interface for the MIMIC-IV ICU LOS model")

left, right = st.columns([2, 1])
payload = predictor.default_payload()

with left:
    st.subheader("Clinical quick input")
    cat_cols = schema.get("core_categorical_inputs", [])
    num_cols = schema.get("core_numeric_inputs", [])

    c1, c2 = st.columns(2)
    for i, col in enumerate(cat_cols):
        choices = schema.get("categorical_choices", {}).get(col, ["Unknown"])
        default = schema.get("categorical_defaults", {}).get(col, choices[0] if choices else "Unknown")
        target_col = c1 if i % 2 == 0 else c2
        payload[col] = target_col.selectbox(col, choices, index=choices.index(default) if default in choices else 0)

    n1, n2 = st.columns(2)
    for i, col in enumerate(num_cols):
        default = float(schema.get("numeric_defaults", {}).get(col, 0.0))
        rng = schema.get("numeric_ranges", {}).get(col, {})
        help_text = None
        if rng:
            help_text = f"Training distribution: p01={rng.get('p01')}, median={rng.get('median')}, p99={rng.get('p99')}"
        target_col = n1 if i % 2 == 0 else n2
        payload[col] = target_col.number_input(col, value=default, help=help_text)

with right:
    st.subheader("Prediction")
    if st.button("Predict ICU LOS", type="primary", use_container_width=True):
        output = predictor.predict(payload)
        st.metric("Predicted ICU LOS", f"{output['predicted_icu_los_days']:.2f} days")
        interval = output.get("approx_global_90pct_interval_days")
        if interval:
            st.write(f"Approx. 90% interval: **{interval[0]}–{interval[1]} days**")
        risks = output.get("long_stay_risk_probabilities", {})
        if risks:
            st.write("Long-stay risk probabilities")
            for label, prob in risks.items():
                st.write(f"- {label}: **{prob}**")
        st.info(output.get("reliability_note", ""))
        st.json(output)

st.divider()
with st.expander("Advanced JSON input"):
    json_text = st.text_area("Full feature JSON", value=json.dumps(predictor.default_payload(), indent=2), height=500)
    if st.button("Predict from JSON"):
        try:
            output = predictor.predict_json(json_text)
            st.json(output)
        except Exception as exc:
            st.error(f"{type(exc).__name__}: {exc}")

with st.expander("Model metadata"):
    st.json(predictor.metadata)
