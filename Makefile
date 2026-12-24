.PHONY: install train evaluate serve drift test docker-build docker-run

install:
	pip install -r requirements.txt

train:
	python -m src.train

evaluate:
	python -m src.evaluate

serve:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

drift:
	python -m src.drift_monitor --mode simulate

drift-prod:
	python -m src.drift_monitor --mode production

test:
	pytest -v

docker-build:
	docker build -t fraud-detection-api:latest .

docker-run:
	docker run -p 8000:8000 -v $(PWD)/models:/app/models fraud-detection-api:latest
