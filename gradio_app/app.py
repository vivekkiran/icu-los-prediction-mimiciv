from __future__ import annotations

import json
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.inference import ICULOSPredictor

predictor = ICULOSPredictor(ROOT / "model")
schema = predictor.schema


def build_payload(*values):
    payload = {}
    keys = schema.get("core_categorical_inputs", []) + schema.get("core_numeric_inputs", [])
    for key, value in zip(keys, values):
        payload[key] = value
    return payload


def predict_core(*values):
    payload = build_payload(*values)
    return predictor.predict(payload)


def predict_advanced(json_text: str):
    try:
        return predictor.predict_json(json_text)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


core_inputs = []
for col in schema.get("core_categorical_inputs", []):
    choices = schema.get("categorical_choices", {}).get(col, ["Unknown"])
    default = schema.get("categorical_defaults", {}).get(col, choices[0] if choices else "Unknown")
    core_inputs.append(gr.Dropdown(choices=choices, value=default, label=col))

for col in schema.get("core_numeric_inputs", []):
    default = float(schema.get("numeric_defaults", {}).get(col, 0.0))
    core_inputs.append(gr.Number(value=default, label=col))

sample_json = json.dumps(predictor.default_payload(), indent=2)

with gr.Blocks(title="ICU LOS Prediction", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# ICU Length-of-Stay Prediction")
    gr.Markdown(
        "Portable decision-support prototype using first-24-hour ICU features, prior diagnosis history, "
        "prior hospital/ICU utilization, and long-stay risk classifiers when available."
    )
    with gr.Tab("Clinical quick input"):
        with gr.Row():
            with gr.Column(scale=2):
                for component in core_inputs:
                    component.render()
            with gr.Column(scale=1):
                output_core = gr.JSON(label="Prediction output")
                button_core = gr.Button("Predict", variant="primary")
        button_core.click(fn=predict_core, inputs=core_inputs, outputs=output_core)
    with gr.Tab("Advanced JSON input"):
        json_box = gr.Textbox(value=sample_json, lines=26, label="Full patient feature JSON")
        output_json = gr.JSON(label="Prediction output")
        button_json = gr.Button("Predict from JSON", variant="primary")
        button_json.click(fn=predict_advanced, inputs=json_box, outputs=output_json)
    with gr.Accordion("Model information", open=False):
        gr.JSON(value=predictor.metadata, label="Metadata")
        gr.JSON(value={
            "core_categorical_inputs": schema.get("core_categorical_inputs", []),
            "core_numeric_inputs": schema.get("core_numeric_inputs", []),
            "feature_count": len(schema.get("feature_cols", [])),
        }, label="Feature schema summary")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
