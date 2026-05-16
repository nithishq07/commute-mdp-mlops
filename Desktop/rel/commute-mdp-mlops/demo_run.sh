#!/usr/bin/env bash
# Commute MDP MLOps - Automated Demo Script
# This script runs the full experiment pipeline, launches MLflow, and starts the Streamlit dashboard.

set -e

echo "=========================================================="
echo "🚴 Urban Commute MDP Planner - Automated Demo Pipeline 🚴"
echo "=========================================================="

echo "[1/4] Running automated tests..."
pytest tests/ -v
echo "✅ Tests passed."

echo ""
echo "[2/4] Running full experiment and evaluation pipeline..."
echo "This will run Value Iteration, Q-Learning, Baselines, and Sensitivity Analysis."
echo "Please wait, as Q-learning (50k episodes) might take a minute..."
python -m src.experiments
echo "✅ Experiments and evaluation completed."

echo ""
echo "[3/4] Starting MLflow Tracking Server..."
export MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
# Stop existing MLflow if running
pkill -f "mlflow server" || true
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 0.0.0.0 --port 5001 &
MLFLOW_PID=$!
echo "✅ MLflow Server running on http://localhost:5001"

echo ""
echo "[4/4] Starting Streamlit Dashboard..."
# Stop existing Streamlit if running
pkill -f "streamlit run" || true
streamlit run streamlit_app.py &
STREAMLIT_PID=$!
echo "✅ Streamlit running on http://localhost:8501"

echo ""
echo "=========================================================="
echo "🎉 DEMO READY 🎉"
echo "Access the Streamlit Dashboard: http://localhost:8501"
echo "Access MLflow Tracking UI: http://localhost:5001"
echo "Press Ctrl+C to stop all services."
echo "=========================================================="

# Wait for user interrupt to kill background processes
trap "echo '\nStopping services...'; kill $MLFLOW_PID; kill $STREAMLIT_PID; exit 0" SIGINT SIGTERM
wait
