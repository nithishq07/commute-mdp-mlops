import os
import subprocess
import sys
import time

def run_command(command, background=False):
    print(f"\n>>> Running: {command}")
    if background:
        return subprocess.Popen(command, shell=True)
    else:
        result = subprocess.run(command, shell=True)
        if result.returncode != 0:
            print(f"Command failed with exit code {result.returncode}")
            sys.exit(result.returncode)
        return result

def main():
    print("==========================================================")
    print("🚴 Urban Commute MDP Planner - Automated Demo Pipeline 🚴")
    print("==========================================================")
    
    print("\n[1/4] Running automated tests...")
    run_command("pytest tests/ -v")
    
    print("\n[2/4] Running full experiment and evaluation pipeline...")
    print("This will run Value Iteration, Q-Learning, Baselines, and Sensitivity Analysis.")
    print("Please wait, as Q-learning (50k episodes) might take a minute...")
    run_command("python -m src.experiments")
    
    print("\n[3/4] Starting MLflow Tracking Server...")
    # Kill any existing mlflow server on port 5001
    subprocess.run("pkill -f 'mlflow server'", shell=True, stderr=subprocess.DEVNULL)
    os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///mlflow.db"
    mlflow_proc = run_command("mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 0.0.0.0 --port 5001", background=True)
    
    print("\n[4/4] Starting Streamlit Dashboard...")
    # Kill any existing streamlit server
    subprocess.run("pkill -f 'streamlit run'", shell=True, stderr=subprocess.DEVNULL)
    streamlit_proc = run_command("streamlit run streamlit_app.py", background=True)
    
    print("\n==========================================================")
    print("🎉 DEMO READY 🎉")
    print("Access the Streamlit Dashboard: http://localhost:8501")
    print("Access MLflow Tracking UI: http://localhost:5001")
    print("Press Ctrl+C to stop all services.")
    print("==========================================================\n")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping services...")
        mlflow_proc.terminate()
        streamlit_proc.terminate()
        sys.exit(0)

if __name__ == "__main__":
    main()
