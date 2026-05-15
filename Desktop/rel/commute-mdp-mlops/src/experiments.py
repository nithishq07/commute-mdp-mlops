"""
Orchestrate full MLOps experiment runs and report generation.

Usage:
    python -m src.experiments
"""

import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluate import run_full_evaluation
from src.train import load_config, run_experiment


DEFAULT_CONFIGS: List[str] = [
    "configs/value_iteration.yaml",
    "configs/q_learning.yaml",
    "configs/baseline.yaml",
    "configs/baseline_always_bike.yaml",
    "configs/sensitivity_high_beta.yaml",
    "configs/sensitivity_high_rain.yaml",
    "configs/sensitivity_high_traffic.yaml",
]


def main() -> None:
    print("=== Commute MDP Experiment Orchestration ===")
    for config_path in DEFAULT_CONFIGS:
        print(f"\nRunning experiment config: {config_path}")
        config = load_config(config_path)
        run_experiment(config, config_path=config_path)

    print("\nRunning full evaluation and report generation...")
    run_full_evaluation()
    print("\nAll experiments and evaluation completed successfully.")


if __name__ == "__main__":
    main()
