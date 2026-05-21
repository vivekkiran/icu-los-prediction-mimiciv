# Deployment Guide

**Project:** ICU Length-of-Stay Prediction Using MIMIC-IV  
**Authors:** Vivek Kiran Ballakur, Ariadna Bascuñana, Yassir Hamdan  
**Institution:** Universitat de Barcelona  
**Date:** May 2026

## Recommended deployment model

Training and feature extraction remain in the notebook. The deployed application uses only exported artifacts:

```text
model/icu_los_best_model.joblib
model/icu_los_feature_schema.json
model/icu_los_model_metadata.json
```

The deployed application does not require BigQuery credentials and does not include raw MIMIC-IV records.

## Streamlit Cloud

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, select `streamlit_app/streamlit_app.py` as the app entrypoint.
3. Set Python version to 3.12.
4. Make sure the `model/` directory contains exported artifacts.
5. Deploy.

## Hugging Face Spaces / Gradio

1. Create a Gradio Space.
2. Upload the repository files.
3. Use `gradio_app/app.py` as the app file if required.
4. Include `requirements.txt`.
5. Include the exported `model/` artifacts.

## Local validation

```bash
python scripts/validate_artifacts.py
streamlit run streamlit_app/streamlit_app.py
```

## Dashboard contents

The Streamlit dashboard contains:

- clinical form input
- JSON input
- predicted ICU LOS
- prediction interval visualization
- long-stay risk visualization
- model comparison plots
- feature schema composition
- optional feature-importance plot
- batch prediction
