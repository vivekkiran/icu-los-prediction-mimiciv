# ICU LOS Prediction Deployment Package

Author: Vivek Kiran Ballakur, Ariadna Bascuñana, Yassir Hamdan

This folder contains a portable deployment package for the ICU length-of-stay prediction model.

## Local Gradio

```bash
./run_local.sh gradio
```

Open `http://localhost:7860`.

## Local Streamlit

```bash
./run_local.sh streamlit
```

Open `http://localhost:8501`.

## Docker Gradio

```bash
docker build -f Dockerfile.gradio -t icu-los-gradio .
docker run --rm -p 7860:7860 icu-los-gradio
```

## Docker Streamlit

```bash
docker build -f Dockerfile.streamlit -t icu-los-streamlit .
docker run --rm -p 8501:8501 icu-los-streamlit
```

## Hugging Face Spaces Gradio

Copy `gradio_app/app.py`, `gradio_app/README.md`, `gradio_app/requirements.txt`, `common/`, and `model/` into a Hugging Face Space repository.

## Streamlit Community Cloud

Use `streamlit_app/streamlit_app.py` as the app entrypoint and include `requirements.txt`, `common/`, and `model/` in the GitHub repository.

## Model reliability note

The model is most reliable for short-to-moderate ICU stays. Rare prolonged ICU stays may be underpredicted; long-stay classifiers and intervals should be interpreted alongside the point estimate.
