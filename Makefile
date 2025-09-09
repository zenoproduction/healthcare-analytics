install:
	python -m venv .venv && . .venv/bin/activate && pip install -U pip -r requirements.txt

data:
	python scripts/fetch_diabetes.py
	python scripts/fetch_heart.py
	python scripts/fetch_stroke.py

run-stroke:
	streamlit run apps/stroke_risk_streamlit/app.py
