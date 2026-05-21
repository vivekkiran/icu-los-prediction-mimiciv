"""Streamlit dashboard for ICU length-of-stay prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go
except ModuleNotFoundError as exc:
    st.set_page_config(page_title="ICU LOS Prediction", page_icon="🏥", layout="wide")
    st.error("Plotly is required for this dashboard but is not installed in the deployment environment.")
    st.code("pip install -r requirements.txt", language="bash")
    st.markdown("Redeploy after adding `plotly==5.24.1` to the repository requirements file.")
    st.stop()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.inference import ICULOSPredictor, find_model_dir

PROJECT_TITLE = "ICU Length-of-Stay Prediction Using MIMIC-IV"
AUTHORS = "Vivek Kiran Ballakur, Ariadna Bascuñana, Yassir Hamdan"
AFFILIATION = "Universitat de Barcelona"
PROJECT_DATE = "May 2026"

st.set_page_config(
    page_title="ICU LOS Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading ICU LOS model")
def load_predictor() -> ICULOSPredictor:
    return ICULOSPredictor(find_model_dir(ROOT))


def _records_to_df(records: Any) -> pd.DataFrame:
    if isinstance(records, pd.DataFrame):
        return records.copy()
    if isinstance(records, list):
        return pd.DataFrame(records)
    if isinstance(records, dict):
        return pd.DataFrame([records])
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_results_from_artifacts(model_dir_text: str, metadata_json: str) -> pd.DataFrame:
    model_dir = Path(model_dir_text)
    metadata = json.loads(metadata_json)
    candidates = [
        model_dir / "icu_los_model_results.csv",
        model_dir / "model_results.csv",
        model_dir / "results.csv",
    ]
    for path in candidates:
        if path.exists():
            try:
                return pd.read_csv(path)
            except Exception:
                pass
    return _records_to_df(metadata.get("metrics", []))


@st.cache_data(show_spinner=False)
def load_feature_importance(model_dir_text: str, metadata_json: str) -> pd.DataFrame:
    model_dir = Path(model_dir_text)
    metadata = json.loads(metadata_json)
    candidates = [
        model_dir / "feature_importance.csv",
        model_dir / "icu_los_feature_importance.csv",
        model_dir / "xgboost_feature_importance.csv",
    ]
    for path in candidates:
        if path.exists():
            try:
                df = pd.read_csv(path)
                if {"feature", "importance"}.issubset(df.columns):
                    return df
            except Exception:
                pass
    return _records_to_df(metadata.get("feature_importance", []))


def make_model_comparison_fig(results_df: pd.DataFrame, metric: str) -> Optional[go.Figure]:
    if results_df.empty or metric not in results_df.columns or "model_name" not in results_df.columns:
        return None
    df = results_df[["model_name", metric]].dropna().copy()
    if df.empty:
        return None
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df = df.dropna().sort_values(metric, ascending=(metric != "r2_score"))
    if df.empty:
        return None
    title_map = {
        "mae_days": "Mean Absolute Error by Model",
        "rmse_days": "Root Mean Squared Error by Model",
        "r2_score": "R² by Model",
    }
    label_map = {
        "mae_days": "MAE (days)",
        "rmse_days": "RMSE (days)",
        "r2_score": "R²",
    }
    fig = px.bar(
        df,
        x=metric,
        y="model_name",
        orientation="h",
        text=df[metric].map(lambda x: f"{x:.3f}"),
        title=title_map.get(metric, metric),
        labels={metric: label_map.get(metric, metric), "model_name": "Model"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=340, margin=dict(l=20, r=60, t=55, b=25), yaxis=dict(autorange="reversed"))
    return fig


def make_feature_group_fig(schema: Dict[str, Any]) -> go.Figure:
    numeric = schema.get("numeric_features", []) or []
    categorical = schema.get("categorical_features", []) or []
    values = [len(numeric), len(categorical)]
    labels = ["Numeric features", "Categorical features"]
    fig = px.pie(values=values, names=labels, title="Feature Schema Composition", hole=0.45)
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=55, b=25))
    return fig


def make_feature_importance_fig(importance_df: pd.DataFrame) -> Optional[go.Figure]:
    if importance_df.empty or not {"feature", "importance"}.issubset(importance_df.columns):
        return None
    df = importance_df.copy()
    df["importance"] = pd.to_numeric(df["importance"], errors="coerce")
    df = df.dropna().sort_values("importance", ascending=False).head(20)
    if df.empty:
        return None
    df = df.iloc[::-1]
    fig = px.bar(
        df,
        x="importance",
        y="feature",
        orientation="h",
        title="Top Feature Importances",
        labels={"importance": "Importance", "feature": "Feature"},
    )
    fig.update_layout(height=620, margin=dict(l=20, r=40, t=55, b=25))
    return fig


def make_prediction_interval_fig(pred_days: float, interval: Optional[List[float]]) -> go.Figure:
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
        text=[f"Lower: {low:.2f} d", f"Prediction: {pred_days:.2f} d", f"Upper: {high:.2f} d"],
        hoverinfo="text",
    ))
    fig.add_shape(type="line", x0=low, x1=high, y0=0, y1=0, line=dict(width=5))
    fig.update_layout(
        title="Predicted ICU LOS with Approximate Interval",
        xaxis_title="Days",
        yaxis=dict(showticklabels=False),
        height=260,
        margin=dict(l=20, r=20, t=55, b=35),
    )
    return fig


def make_risk_fig(risks: Dict[str, Optional[float]]) -> Optional[go.Figure]:
    rows = []
    label_map = {
        "los_gt_7d": "LOS > 7 days",
        "los_gt_14d": "LOS > 14 days",
        "los_gt_21d": "LOS > 21 days",
    }
    for key, value in (risks or {}).items():
        if value is not None:
            rows.append({"risk": label_map.get(key, key), "probability": 100 * float(value)})
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values("probability", ascending=True)
    fig = px.bar(
        df,
        x="probability",
        y="risk",
        orientation="h",
        text=df["probability"].map(lambda x: f"{x:.1f}%"),
        title="Long-Stay Risk Probabilities",
        labels={"probability": "Probability (%)", "risk": "Risk threshold"},
        range_x=[0, 100],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=280, margin=dict(l=20, r=60, t=55, b=25))
    return fig


def make_payload_template_csv(defaults: Dict[str, Any]) -> bytes:
    return pd.DataFrame([defaults]).to_csv(index=False).encode("utf-8")


try:
    predictor = load_predictor()
except Exception as exc:
    st.error("The prediction model could not be loaded.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.markdown(
        "Place the exported model files in the `model/` directory and redeploy. Required files: "
        "`icu_los_best_model.joblib`, `icu_los_feature_schema.json`, and `icu_los_model_metadata.json`."
    )
    st.stop()

schema = predictor.expected_input_schema()
defaults = predictor.default_payload()
metadata = predictor.metadata
model_dir = predictor.model_dir
metadata_json = json.dumps(metadata, default=str)
results_df = load_results_from_artifacts(str(model_dir), metadata_json)
importance_df = load_feature_importance(str(model_dir), metadata_json)

st.markdown(
    f"""
    <div style="padding:1.2rem 1.35rem; border-radius:1.1rem; border:1px solid rgba(120,120,120,0.22); margin-bottom:1rem; background:linear-gradient(135deg, rgba(31,119,180,0.10), rgba(44,160,44,0.08));">
        <div style="font-size:2.15rem; font-weight:780; line-height:1.14;">{PROJECT_TITLE}</div>
        <div style="font-size:1.02rem; margin-top:0.45rem; opacity:0.86;">{AFFILIATION} · {PROJECT_DATE}</div>
        <div style="font-size:0.98rem; margin-top:0.25rem; opacity:0.80;">{AUTHORS}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Project")
    st.write(PROJECT_TITLE)
    st.markdown("### Authors")
    st.write(AUTHORS)
    st.markdown("### Institution")
    st.write(AFFILIATION)
    st.markdown("### Date")
    st.write(PROJECT_DATE)
    st.divider()
    st.write("Deployment uses exported model artifacts only. BigQuery and raw MIMIC-IV records are not used during inference.")
    st.download_button(
        "Download input template CSV",
        data=make_payload_template_csv(defaults),
        file_name="icu_los_input_template.csv",
        mime="text/csv",
    )

prediction_tab, dashboard_tab, batch_tab, schema_tab = st.tabs([
    "Prediction",
    "Model dashboard",
    "Batch prediction",
    "Feature schema",
])

with prediction_tab:
    st.subheader("Patient-level ICU LOS prediction")
    input_mode = st.radio("Input mode", ["Clinical form", "JSON payload"], horizontal=True)
    payload: Dict[str, Any] = {}

    if input_mode == "Clinical form":
        st.markdown("#### Patient context")
        cat_cols = st.columns(3)
        for idx, feature in enumerate(schema.get("categorical_features", [])):
            choices = schema.get("categorical_choices", {}).get(feature)
            default = str(defaults.get(feature, "Unknown"))
            with cat_cols[idx % 3]:
                if choices:
                    str_choices = [str(x) for x in choices]
                    index = str_choices.index(default) if default in str_choices else 0
                    payload[feature] = st.selectbox(feature, str_choices, index=index)
                else:
                    payload[feature] = st.text_input(feature, value=default)

        st.markdown("#### First-24-hour measurements and prior history")
        num_cols = st.columns(4)
        for idx, feature in enumerate(schema.get("numeric_features", [])):
            value = float(defaults.get(feature, 0.0))
            with num_cols[idx % 4]:
                payload[feature] = st.number_input(feature, value=value, step=1.0, format="%.4f")
    else:
        sample = json.dumps(defaults, indent=2)
        json_text = st.text_area("Patient feature payload", value=sample, height=460)
        try:
            payload = json.loads(json_text) if json_text.strip() else {}
        except json.JSONDecodeError as exc:
            st.error(f"Invalid JSON: {exc}")
            payload = {}

    if st.button("Predict ICU length of stay", type="primary", use_container_width=True):
        result = predictor.predict(payload)
        pred_days = float(result["predicted_icu_los_days"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted ICU LOS", f"{pred_days:.2f} days")
        c2.metric("Predicted ICU LOS", f"{result['predicted_icu_los_hours']:.1f} hours")
        c3.metric("Model", str(result.get("best_model", "ICU LOS model")))

        left, right = st.columns([1, 1])
        with left:
            st.plotly_chart(
                make_prediction_interval_fig(pred_days, result.get("approx_global_90pct_interval_days")),
                use_container_width=True,
            )
        with right:
            risk_fig = make_risk_fig(result.get("long_stay_risk_probabilities") or {})
            if risk_fig is not None:
                st.plotly_chart(risk_fig, use_container_width=True)
            else:
                st.info("Long-stay classifiers were not included in the exported artifact bundle.")

        note = result.get("reliability_note")
        if note:
            st.warning(note)

        with st.expander("Prediction JSON"):
            st.json(result)

with dashboard_tab:
    st.subheader("Model performance and artifacts")
    if not results_df.empty:
        cols = st.columns(3)
        for metric, col in zip(["mae_days", "rmse_days", "r2_score"], cols):
            fig = make_model_comparison_fig(results_df, metric)
            if fig is not None:
                col.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Results table")
        st.dataframe(results_df, use_container_width=True)
    else:
        st.info("No model comparison table was found in the exported artifacts.")

    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(make_feature_group_fig(schema), use_container_width=True)
    with right:
        fi_fig = make_feature_importance_fig(importance_df)
        if fi_fig is not None:
            st.plotly_chart(fi_fig, use_container_width=True)
        else:
            st.info("Feature-importance data were not found in the exported artifacts.")

    intervals = metadata.get("interval_summary") or metadata.get("empirical_interval_summary") or []
    if intervals:
        st.markdown("#### Prediction interval calibration")
        st.dataframe(_records_to_df(intervals), use_container_width=True)

    long_stay_metrics = metadata.get("long_stay_classifier_metrics") or []
    if long_stay_metrics:
        st.markdown("#### Long-stay classifier metrics")
        long_df = _records_to_df(long_stay_metrics)
        st.dataframe(long_df, use_container_width=True)

with batch_tab:
    st.subheader("Batch prediction from CSV")
    st.write("Upload a CSV using the feature names in the schema. Missing values are filled from the exported defaults.")
    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            outputs = []
            for _, row in batch_df.iterrows():
                outputs.append(predictor.predict(row.dropna().to_dict()))
            output_df = pd.concat([batch_df.reset_index(drop=True), pd.DataFrame(outputs)], axis=1)
            st.success(f"Predicted {len(output_df)} row(s).")
            st.dataframe(output_df, use_container_width=True)
            st.download_button(
                "Download predictions CSV",
                data=output_df.to_csv(index=False).encode("utf-8"),
                file_name="icu_los_batch_predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Batch prediction failed: {type(exc).__name__}: {exc}")

with schema_tab:
    st.subheader("Expected model input schema")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total features", len(schema.get("feature_cols", [])))
    c2.metric("Numeric features", len(schema.get("numeric_features", [])))
    c3.metric("Categorical features", len(schema.get("categorical_features", [])))
    st.json(schema)

st.markdown(
    f"""
    <hr style="margin-top:2rem; margin-bottom:0.75rem;">
    <div style="font-size:0.9rem; opacity:0.72;">
        {PROJECT_TITLE} · {AFFILIATION} · {PROJECT_DATE}<br>{AUTHORS}
    </div>
    """,
    unsafe_allow_html=True,
)
