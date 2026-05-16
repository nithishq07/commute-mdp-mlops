# Real-Time Urban Commute Optimization Using Markov Decision Processes

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110.0-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-2.11.1-0194E2.svg?logo=mlflow)](https://mlflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32.2-FF4B4B.svg?logo=streamlit)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED.svg?logo=docker)](https://www.docker.com/)

---

## 1. Project Overview

This repository contains an industry-grade, reproducible MLOps pipeline and Reinforcement Learning (RL) solution for optimizing urban commutes. It implements a Markov Decision Process (MDP) to solve the stochastic mode selection problem under varying environmental conditions (Traffic, Climate, and Wait Times). The project fully integrates rigorous MLOps practices, including automated tracking, reproducibility controls, CI/CD, and robust production monitoring.

## 2. Problem Statement

Urban commuters face daily uncertainty regarding the optimal transport mode (Walk, Bike, Auto, Bus, Metro, Car). Decisions are influenced by stochastic variables such as traffic congestion and weather. This project models the commute as an infinite-horizon discounted MDP. The objective is to compute an optimal policy that minimizes the total expected cost (financial + temporal) across all possible environmental states.

---

## 3. Architecture

The system follows a modular, GitOps-driven architecture:

1.  **Environment Simulator:** Defines the 12-state space, 6-action space, empirical transition matrix, and reward function.
2.  **RL Agents:** Implements Value Iteration (exact DP) and Q-Learning (model-free), alongside deterministic baselines (Always-Bike, Always-Metro).
3.  **MLOps Pipeline (MLflow):** Tracks hyperparameters, metrics, and models. Guarantees reproducibility via strict seed controls and YAML configs.
4.  **Inference Service (FastAPI):** Exposes the converged policy for real-time optimal routing.
5.  **Interactive UI (Streamlit):** Evaluator-friendly dashboard for predictions, sensitivity analyses, and visualization.
6.  **Containerization (Docker):** Bundles the API and MLflow for seamless deployment.

## 4. Folder Structure

```text
commute-mdp-mlops/
├── configs/                # YAML configurations for reproducible experiments
├── src/                    # Core source code
│   ├── agents/             # Value Iteration, Q-Learning, Baseline implementations
│   ├── api.py              # FastAPI Inference Service
│   ├── environment.py      # Commute MDP Environment Definition
│   ├── evaluate.py         # Full Evaluation & Plot Generation Pipeline
│   ├── experiments.py      # Automated Orchestrator for all experiments
│   └── train.py            # MLflow Tracking & Training Pipeline
├── tests/                  # Pytest Unit Tests
├── scripts/                # Utility scripts (monitor.py for drift detection)
├── results/                # [Generated] Evaluation reports, plots, & policy JSONs
├── mlruns/                 # [Generated] MLflow local tracking artifacts
├── .github/workflows/      # GitHub Actions CI/CD configuration
├── docker-compose.yml      # Multi-container orchestration (FastAPI + MLflow)
├── Dockerfile              # Container definition for the API
├── demo_run.sh             # Automated Demo execution script
├── monitoring_plan.md      # Detailed Production Monitoring Strategy
├── report.md               # Research-grade evaluation report
├── requirements.txt        # Python dependencies
└── streamlit_app.py        # Streamlit Evaluation & Prediction Dashboard
```

---

## 5. Stakeholders

*   **Daily Commuters:** Benefit from real-time, data-driven commute mode recommendations that minimize time and cost.
*   **Urban Mobility Planners:** Can leverage the sensitivity analysis to understand infrastructure bottlenecks (e.g., Metro capacity needs during rain).
*   **Transport Authorities:** Can utilize transition drift data to optimize public transport schedules.
*   **MLOps / Data Science Teams:** Can utilize this pipeline as a scalable template for tracking reinforcement learning models in production.

## 6. Functional Requirements

*   **Transport Mode Optimization:** Compute optimal actions across 12 stochastic states.
*   **Policy Evaluation:** Automatically compare RL agents against static baselines.
*   **Experiment Tracking:** Log all metrics, configurations, and artifacts.
*   **Visualization:** Automatically generate convergence plots, heatmaps, and reward distributions.
*   **Monitoring:** Detect data drift and model degradation in production.
*   **Reproducibility:** Guarantee deterministic execution for all experiments.

## 7. Non-Functional Requirements

*   **Modularity:** Clean separation between environment, agents, and MLOps tooling.
*   **Scalability:** Config-driven architecture to easily add new states/actions or hyperparameters.
*   **Deterministic Execution:** Seed-locked random number generators across NumPy and agents.
*   **Maintainability:** Automated CI testing, clear GitOps strategies, and detailed logging.

## 8. Constraints

*   **Finite State Assumptions:** The model simplifies complex continuous traffic dynamics into discrete states (Low, Medium, High).
*   **Synthetic Transition Limitations:** The baseline transition matrix is empirically derived from a 25-day subset, which may not capture rare black-swan events.

## 9. Trade-offs

*   **Value Iteration vs. Q-Learning:** VI is chosen for production because the state space is small and the dynamics are known, allowing immediate, exact convergence. Q-Learning is included for completeness but requires ~50k episodes and is highly sample-inefficient for this specific MDP.
*   **Time vs. Monetary Cost:** The reward function $\beta=3$ heavily penalizes time. This trade-off forces the policy to select the Metro during high traffic, avoiding cheaper but slower modes.

## 10. Risks

*   **Transition Drift:** Sudden infrastructure changes (e.g., road closures) invalidate the transition matrix. Mitigated by `monitor.py` (KL divergence alerts).
*   **Weather Variability:** Abnormal seasonal shifts could violate empirical probabilities.
*   **Policy Instability:** If $\beta$ is adjusted incorrectly, the model may suggest illogical routes.

---

## 11. Installation

```bash
# 1. Create and activate a virtual environment
python3.11 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

## 12. Running Experiments

Experiments are fully automated and configuration-driven.

```bash
# Run a specific experiment:
python -m src.train --config configs/value_iteration.yaml

# Run the complete suite (All agents + Sensitivity + Evaluation):
python -m src.experiments
```

## 13. Reproducibility

Reproducibility is a core tenet of this pipeline:
*   Every experiment captures `config_used.yaml`.
*   A global `seed=2024` is strictly enforced in `src/train.py` and `src/evaluate.py`.
*   MLflow guarantees identical environments and logs the exact state of parameters for every run.
*   Running `python -m src.experiments` is guaranteed to deterministically regenerate the identical policy, plots, and comparison tables.

## 14. MLflow Usage

To view experiment tracking, metrics, and generated artifacts (policy JSONs, convergence plots):

```bash
export MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --port 5001
```
Access the dashboard at `http://localhost:5001`.

## 15. Docker Usage

The project includes a production-ready multi-container setup.

```bash
# Build and start FastAPI and MLflow
docker-compose up --build -d

# API is available at http://localhost:8000
# MLflow is available at http://localhost:5001
```

## 16. Streamlit Usage

The Streamlit app acts as the primary evaluation dashboard, providing real-time predictions, evaluator metrics, generated plots, and sensitivity analysis.

```bash
streamlit run streamlit_app.py
```
Access at `http://localhost:8501`.

## 17. CI/CD Explanation

Continuous Integration is handled via GitHub Actions (`.github/workflows/ci.yml`). 
On every push and pull request to `main` or `dev`:
1.  Python 3.11 environment is built.
2.  Dependencies are installed.
3.  `pytest` executes the full unit test suite (testing the API, Environment, and VI convergence).
This guarantees that no broken code is merged into the master branch.

## 18. Experiment Tracking

We utilize MLflow for rigorous experiment tracking. For every run, the following are automatically generated in timestamped folders and logged to MLflow:
*   `metrics.json` (Convergence delta, Average Reward, Wait Penalties).
*   `policy.json` and `v_star.csv`.
*   `config_used.yaml` (The exact hyperparameter snapshot).
*   Convergence / Reward Distribution Plots.

## 19. Monitoring

A dedicated script (`scripts/monitor.py`) implements the production monitoring strategy defined in `monitoring_plan.md`:
*   **KL Divergence (>0.10):** Detects data drift in state visit frequencies.
*   **Reward Degradation:** Flags if the 7-day rolling average reward drops below expected $V^*(s)$.
*   **Transition Probability Drift:** Detects concept drift requiring model retraining.

## 20. Baseline vs RL Comparison

The `src.experiments` pipeline automatically simulates 1,000 episodes to compare RL against baselines. Example findings:

| Agent | Avg Episode Reward | Policy Match vs VI |
| :--- | :--- | :--- |
| **Value Iteration** | **-24,670.32** | **100.0%** |
| Q-Learning | -24,812.15 | ~91.6% |
| Always-Metro | -26,200.50 | 66.7% |
| Always-Bike | -31,450.10 | 33.3% |

RL decisively outperforms rigid heuristics by dynamically adapting to stochastic states.

## 21. Sensitivity Analysis

The pipeline automatically evaluates the policy's robustness against extreme conditions:
*   **Increased High Traffic:** Mode shifts heavily toward Metro to avoid road penalties.
*   **Increased Rain:** Bike and Walk are penalized; covered transport dominates.
*   **Increased Time Penalty ($\beta=6$):** The model aggressively favors the absolute fastest modes regardless of monetary cost.

## 22. SDG Impact

This project aligns strongly with **UN SDG 11: Sustainable Cities and Communities**.
By optimizing the commute policy, the RL agent favors high-capacity, low-emission public transit (Metro) in 8 out of 12 states (specifically during high traffic and rain). This directly mitigates urban congestion, reduces individual carbon footprints, and promotes sustainable urban mobility. Detailed SDG alignments are visible in the Streamlit UI and `report.md`.

---

## 23. Git Versioning Strategy

This repository employs strict GitOps principles for artifact versioning. We use tags to explicitly mark frozen, reproducible experiment configurations:

*   `exp-value-iteration-v1` — Baseline stable Value Iteration policy.
*   `exp-qlearning-v1` — Q-Learning parameter search checkpoint.
*   `exp-sensitivity-analysis` — Checkpoint for robust traffic/rain modifications.
*   `exp-hightraffic` — Transition matrix optimized for peak-hour models.

**Tagging Command:**
```bash
git tag exp-value-iteration-v1
git push origin exp-value-iteration-v1
```

## 24. Branching Strategy

The repository strictly follows GitFlow:
*   `main`: Production-ready, stable code. Only updated via thoroughly reviewed Pull Requests.
*   `dev`: Integration branch for active MLOps and algorithmic development.
*   `feature/*`: Scoped branches for distinct upgrades (e.g., `feature/add-q-learning`, `feature/streamlit-ui`).

## 25. Rollback Explanation

In the event of severe model degradation (detected via `monitor.py`), the GitOps architecture guarantees a 1-click rollback:
1. Revert to the stable Git tag: `git checkout exp-value-iteration-v1`.
2. Re-run `python -m src.train --config configs/value_iteration.yaml`.
3. Because Random Seeds and configs are strictly tracked, the exact previous, stable policy is deterministically regenerated and instantly served by the FastAPI layer.

---

## 26. Demo Instructions

The repository is configured for an automated, zero-touch demonstration.

Run the provided executable script:
```bash
./demo_run.sh
```

**What the script does:**
1. Validates the environment via `pytest`.
2. Fully executes the RL pipeline, generating all policies, reports, and plots.
3. Launches the **MLflow Tracking Server** (`http://localhost:5001`).
4. Launches the **Streamlit Evaluation Dashboard** (`http://localhost:8501`).

You can visually verify the policy convergence, baseline comparisons, and sensitivity analysis directly in the browser!
