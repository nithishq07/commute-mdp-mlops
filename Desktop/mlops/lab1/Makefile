VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

setup:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "Setup complete. Use 'source .venv/bin/activate' to enter the environment."

run-hello:
	$(PYTHON) src/hello_mlops.py

run-app:
	STUDENT_NAME="Your Name" $(PYTHON) src/app.py

docker-build:
	docker build -t lab1-mlops .

docker-run-hello: docker-build
	docker run --rm lab1-mlops python src/hello_mlops.py

docker-run-app: docker-build
	docker run --rm -e STUDENT_NAME="Your Name" lab1-mlops python src/app.py
