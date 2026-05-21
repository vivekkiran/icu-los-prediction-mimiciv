.PHONY: validate streamlit gradio docker-streamlit docker-gradio

validate:
	python scripts/validate_artifacts.py

streamlit:
	streamlit run streamlit_app/streamlit_app.py

gradio:
	python gradio_app/app.py

docker-streamlit:
	docker build -f Dockerfile.streamlit -t icu-los-streamlit .
	docker run --rm -p 8501:8501 icu-los-streamlit

docker-gradio:
	docker build -f Dockerfile.gradio -t icu-los-gradio .
	docker run --rm -p 7860:7860 icu-los-gradio
