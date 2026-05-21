# ICU Length-of-Stay Prediction Using MIMIC-IV

**Authors:** Vivek Kiran Ballakur, Ariadna Bascuñana, Yassir Hamdan  
**Institution:** Universitat de Barcelona  
**Date:** May 2026

This repository contains the deployment code for the ICU length-of-stay prediction model. The dashboard loads exported model artifacts and does not query BigQuery during inference.

## Dashboard features

- Single-patient ICU length-of-stay prediction
- Approximate prediction interval display
- Long-stay risk probabilities when classifier artifacts are included
- Model-comparison dashboard using exported metrics
- Feature-schema dashboard
- Batch CSV prediction
- Streamlit and Gradio deployment paths
- Docker deployment paths

## Required model files

Place these files in `model/`:

```text
model/icu_los_best_model.joblib
model/icu_los_feature_schema.json
model/icu_los_model_metadata.json
```

Optional:

```text
model/long_stay_classifier_7d.joblib
model/long_stay_classifier_14d.joblib
model/long_stay_classifier_21d.joblib
model/icu_los_model_results.csv
model/feature_importance.csv
```

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/validate_artifacts.py
```

## Streamlit

```bash
streamlit run streamlit_app/streamlit_app.py
```

For Streamlit Community Cloud, set Python to 3.12 and use `streamlit_app/streamlit_app.py` as the entrypoint.

## Gradio

```bash
python gradio_app/app.py
```

## Docker

```bash
docker build -f Dockerfile.streamlit -t icu-los-streamlit .
docker run --rm -p 8501:8501 icu-los-streamlit
```

```bash
docker build -f Dockerfile.gradio -t icu-los-gradio .
docker run --rm -p 7860:7860 icu-los-gradio
```

## Exporting artifacts from the notebook

Use the export section in the notebook after model training. The deployment package expects portable model artifacts only; raw MIMIC-IV data should not be committed.
