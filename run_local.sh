#!/usr/bin/env bash
set -euo pipefail
APP_KIND="${1:-gradio}"
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if [ "$APP_KIND" = "streamlit" ]; then
    streamlit run streamlit_app/streamlit_app.py
else
    python gradio_app/app.py
fi
