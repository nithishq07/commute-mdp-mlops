# Commute MDP MLOps Project

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110.0-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-2.11.1-0194E2.svg?logo=mlflow)](https://mlflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Urban Commute Optimization — Production MLOps

This repository contains a complete Markov Decision Process (MDP) and reinforcement learning pipeline for urban commute optimization. It evaluates:

- **Value Iteration** (exact dynamic programming)
- **Q-Learning** (model-free RL)
- **Fixed baselines** (Always-Metro, Always-Bike, Random)

The system is built for reproducibility, experiment tracking, evaluation, monitoring, and deployment.

---

## What is included

### Architecture
The project follows a modular MLOps architecture:
1. **Environment (MDP)**: Defines the state space, action space, transition dynamics, and reward decomposition.
2. **Agents**: Implements Value Iteration (exact DP), Q-Learning (model-free RL), and baseline policies.
3. **Training & Experiment Tracking**: Uses MLflow for hyperparameter tracking, model artifact logging, and reproducibility.
4. **Evaluation**: Generates comprehensive comparisons, sensitivity analyses, and visualization plots.
5. **Serving & API**: Exposes the optimal policy via a stateless FastAPI application.
6. **Dashboard**: A Streamlit interface for interactive predictions and result visualization.
7. **Monitoring**: A detailed monitoring plan for tracking data drift, concept drift, and reward degradation.

- `src/environment.py` — commute MDP model, reward decomposition, and transition dynamics
- `src/agents/` — VI, Q-Learning, and baseline policy implementations
- `src/train.py` — config-driven experiments with MLflow tracking
- `src/evaluate.py` — full comparison reports, plots, and sensitivity analysis
- `src/api.py` — FastAPI inference service with precomputed VI policy
- `streamlit_app.py` — interactive dashboard for predictions and results
- `configs/` — reusable YAML experiment configuration files
- `docker-compose.yml` + `Dockerfile` — containerized API and MLflow deployment
- `monitoring_plan.md` — production monitoring strategy
- `report.md` — research-grade project summary

---

## Folder structure

```text
commute-mdp-mlops/
├── configs/
│   ├── baseline.yaml
│   ├── baseline_always_bike.yaml
│   ├── q_learning.yaml
│   ├── sensitivity_high_beta.yaml
│   ├── sensitivity_high_rain.yaml
│   ├── sensitivity_high_traffic.yaml
│   └── value_iteration.yaml
├── src/
│   ├── agents/
│   │   ├── fixed_policy.py
│   │   ├── q_learning.py
│   │   ├── value_iteration.py
│   │   └── __init__.py
│   ├── api.py
│   ├── environment.py
│   ├── evaluate.py
│   ├── experiments.py
│   └── train.py
├── tests/
├── .github/workflows/ci.yml
├── docker-compose.yml
├── Dockerfile
├── monitoring_plan.md
├── README.md
├── report.md
├── requirements.txt
└── streamlit_app.py
```

---

## Installation

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Requirements

The project depends on:

- Python 3.11+
- numpy
- pandas
- matplotlib
- seaborn
- scipy
- pyyaml
- mlflow
- fastapi
- uvicorn
- streamlit
- pytest

---

## Experiment tracking and reproducibility

All experiments are driven by YAML configurations. The canonical reproducible command is:

```bash
python -m src.train --config configs/value_iteration.yaml
```

This command:

- loads experiment settings from YAML
- uses a deterministic seed (`2024`) for reproducibility
- writes artifacts under `results/<experiment_name>_<timestamp>/`
- logs parameters, metrics, and files to MLflow

Each timestamped run folder now includes:

- `metrics.json`
- `policy.json`
- `config_used.yaml`
- `evaluation_report.json`
- `convergence.png` or `training_curve.png`
- `q_table.csv` / `v_star.csv`

---

## Running experiments

Run the main experiments one by one:

```bash
python -m src.train --config configs/value_iteration.yaml
python -m src.train --config configs/q_learning.yaml
python -m src.train --config configs/baseline.yaml
python -m src.train --config configs/baseline_always_bike.yaml
```

Run the full evaluation pipeline and generate comparative reports:

```bash
python -m src.evaluate
```

Or execute the end-to-end experiment flow:

```bash
python -m src.experiments
```

---

## MLflow usage

Start the local MLflow server and view experiment runs:

```bash
export MLFLOW_TRACKING_URI="file://$(pwd)/mlruns"
python -m src.train --config configs/value_iteration.yaml
mlflow ui --backend-store-uri "mlruns" --default-artifact-root "mlruns" --port 5001
```

Then open:

- `http://localhost:5001` for MLflow
- `http://localhost:8000/docs` for FastAPI docs

---

## Docker usage

Build and start the full stack:

```bash
docker-compose up --build -d
```

- API: `http://localhost:8000`
- MLflow UI: `http://localhost:5001`

Stop the stack:

```bash
docker-compose down
```

---

## Streamlit dashboard / Demo instructions

Start the local interactive demo dashboard with:

```bash
streamlit run streamlit_app.py
```

The app visualizes:

- commute recommendations
- evaluation results
- policy and reward plots

---

## Monitoring plan

The production monitoring strategy is documented in `monitoring_plan.md` and includes:

- average commute time monitoring
- waiting penalty monitoring
- policy drift monitoring
- transition probability drift detection
- reward degradation alerts
- abnormal traffic and rain-condition sensitivity
- transport-mode usage distribution

---

## Baseline vs RL comparison

The project now generates a comparison table and exports multiple formats:

- `results/comparison_table.csv`
- `results/comparison_table.json`
- `results/comparison_table.md`

The comparison covers:

- average reward
- average commute time
- average wait penalty
- average transport cost

---

## Sensitivity analysis

The evaluation pipeline also produces sensitivity analysis for:

- increased high traffic probability
- increased rain probability
- increased time penalty (`beta`)

Outputs include:

- policy shift tables
- sensitivity plots
- summary reports

---

## Sustainable Development Goals (SDG)

This project aligns with **UN SDG 11: Sustainable Cities and Communities**.
The optimal policy favors Metro under high traffic and rain, reducing congestion,
vehicle emissions, and travel waste. The model supports sustainable transport
by recommending high-capacity, low-impact mobility options during adverse
commuting conditions.

---

## Validation

Run the test suite and verify the full pipeline:

```bash
pytest tests/ -v
python -m src.train --config configs/value_iteration.yaml
python -m src.train --config configs/q_learning.yaml
python -m src.train --config configs/baseline.yaml
python -m src.evaluate
python -m src.experiments
```

---

## Git versioning and experiment tags

The repository is prepared for experiment-based versioning. Suggested tags:

- `exp-value-iteration-v1`
- `exp-qlearning-v1`
- `exp-beta-analysis`
- `exp-hightraffic`

Create tags with:

```bash
git tag exp-value-iteration-v1
git push origin exp-value-iteration-v1
```

---

## References

1. Khani, A., & Boyles, S. D. (2018). *A Markov decision process formulation for the mode selection problem.*
