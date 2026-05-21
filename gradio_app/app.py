"""Gradio dashboard for ICU length-of-stay prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.inference import ICULOSPredictor, find_model_dir

PROJECT_TITLE = "ICU Length-of-Stay Prediction Using MIMIC-IV"
AUTHORS = "Vivek Kiran Ballakur, Ariadna Bascuñana, Yassir Hamdan"
AFFILIATION = "Universitat de Barcelona"
PROJECT_DATE = "May 2026"

predictor = ICULOSPredictor(find_model_dir(ROOT))
default_payload = predictor.default_payload()
schema = predictor.expected_input_schema()
metadata = predictor.metadata
model_dir = predictor.model_dir


def _records_to_df(records: Any) -> pd.DataFrame:
    if isinstance(records, pd.DataFrame):
        return records.copy()
    if isinstance(records, list):
        return pd.DataFrame(records)
    if isinstance(records, dict):
        return pd.DataFrame([records])
    return pd.DataFrame()


def load_results() -> pd.DataFrame:
    for name in ["icu_los_model_results.csv", "model_results.csv", "results.csv"]:
        path = model_dir / name
        if path.exists():
            try:
                return pd.read_csv(path)
            except Exception:
                pass
    return _records_to_df(metadata.get("metrics", []))


def model_comparison_plot(metric: str = "mae_days") -> go.Figure:
    df = load_results()
    if df.empty or metric not in df.columns or "model_name" not in df.columns:
        fig = go.Figure()
        fig.update_layout(title="Model comparison data not found")
        return fig
    df = df[["model_name", metric]].copy()
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df = df.dropna().sort_values(metric, ascending=(metric != "r2_score"))
    fig = px.bar(df, x=metric, y="model_name", orientation="h", title="Model Comparison", text=metric)
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(height=360, yaxis=dict(autorange="reversed"))
    return fig


def risk_plot(result: Dict[str, Any]) -> go.Figure:
    risks = result.get("long_stay_risk_probabilities") or {}
    rows = []
    label_map = {"los_gt_7d": "LOS > 7 days", "los_gt_14d": "LOS > 14 days", "los_gt_21d": "LOS > 21 days"}
    for key, value in risks.items():
        if value is not None:
            rows.append({"risk": label_map.get(key, key), "probability": 100 * float(value)})
    if not rows:
        fig = go.Figure()
        fig.update_layout(title="Long-stay risk classifiers not available")
        return fig
    df = pd.DataFrame(rows).sort_values("probability")
    fig = px.bar(df, x="probability", y="risk", orientation="h", text="probability", range_x=[0, 100], title="Long-Stay Risk")
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    return fig


def prediction_interval_plot(result: Dict[str, Any]) -> go.Figure:
    pred_days = float(result["predicted_icu_los_days"])
    interval = result.get("approx_global_90pct_interval_days")
    if interval:
        low, high = float(interval[0]), float(interval[1])
    else:
        low, high = max(pred_days * 0.5, 0.0), pred_days * 1.5
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[low, pred_days, high],
        y=["Estimated range", "Prediction", "Estimated range"],
        mode="markers",
        marker=dict(size=[14, 18, 14]),
    ))
    fig.add_shape(type="line", x0=low, x1=high, y0=0, y1=0, line=dict(width=5))
    fig.update_layout(title="Predicted ICU LOS with Approximate Interval", xaxis_title="Days", yaxis=dict(showticklabels=False), height=280)
    return fig


def predict_from_json(payload_text: str):
    try:
        payload = json.loads(payload_text) if payload_text.strip() else {}
        result = predictor.predict(payload)
        return json.dumps(result, indent=2), prediction_interval_plot(result), risk_plot(result)
    except Exception as exc:
        error = {"error": f"{type(exc).__name__}: {exc}"}
        return json.dumps(error, indent=2), go.Figure(), go.Figure()


def predict_batch(file_obj: Optional[str]) -> Optional[pd.DataFrame]:
    if file_obj is None:
        return None
    df = pd.read_csv(file_obj)
    outputs = []
    for _, row in df.iterrows():
        outputs.append(predictor.predict(row.dropna().to_dict()))
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(outputs)], axis=1)


header = f"""
# {PROJECT_TITLE}

**{AFFILIATION} · {PROJECT_DATE}**  
**Authors:** {AUTHORS}

Early ICU length-of-stay estimation from exported model artifacts. No BigQuery query is executed during inference.
"""

footer = f"""
---
**{PROJECT_TITLE}** · {AFFILIATION} · {PROJECT_DATE}  
{AUTHORS}
"""

with gr.Blocks(title="ICU LOS Prediction") as demo:
    gr.Markdown(header)

    with gr.Tab("Prediction"):
        with gr.Row():
            payload_box = gr.Code(value=json.dumps(default_payload, indent=2), language="json", label="Patient feature payload", lines=26)
            output_box = gr.Code(label="Prediction output", language="json", lines=18)
        predict_button = gr.Button("Predict ICU LOS", variant="primary")
        with gr.Row():
            interval_plot = gr.Plot(label="Prediction interval")
            risk_plot_box = gr.Plot(label="Long-stay risk")
        predict_button.click(fn=predict_from_json, inputs=payload_box, outputs=[output_box, interval_plot, risk_plot_box])

    with gr.Tab("Model dashboard"):
        metric = gr.Dropdown(choices=["mae_days", "rmse_days", "r2_score"], value="mae_days", label="Metric")
        comparison = gr.Plot(value=model_comparison_plot("mae_days"), label="Model comparison")
        metric.change(fn=model_comparison_plot, inputs=metric, outputs=comparison)
        gr.JSON(value=schema, label="Feature schema")

    with gr.Tab("Batch prediction"):
        upload = gr.File(label="CSV input", file_types=[".csv"], type="filepath")
        batch_button = gr.Button("Run batch prediction")
        batch_output = gr.Dataframe(label="Batch predictions", interactive=False)
        batch_button.click(fn=predict_batch, inputs=upload, outputs=batch_output)

    gr.Markdown(footer)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
