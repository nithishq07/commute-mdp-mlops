"""
Training pipeline with MLflow experiment tracking.

Supports three agent types: value_iteration, q_learning, fixed_policy.
Logs all hyperparameters, metrics, and artifacts to MLflow.

Usage:
    python -m src.train --config configs/value_iteration.yaml
    python -m src.train --config configs/q_learning.yaml
    python -m src.train --config configs/baseline.yaml
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import yaml
import subprocess
import time

try:
    import colorama
    colorama.init()
    GREEN = colorama.Fore.GREEN
    YELLOW = colorama.Fore.YELLOW
    CYAN = colorama.Fore.CYAN
    RESET = colorama.Style.RESET_ALL
except ImportError:
    GREEN = YELLOW = CYAN = RESET = ""

# Ensure src is importable when run as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment import CommuteEnv
from src.agents.value_iteration import ValueIterationAgent, PAPER_V_STAR
from src.agents.q_learning import QLearningAgent
from src.agents.fixed_policy import FixedPolicyAgent


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Commute MDP MLOps training pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Override experiment name from config",
    )
    return parser.parse_args()


def load_config(path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    if "version" not in cfg:
        cfg["version"] = "v1"
    if "experiment_name" not in cfg:
        # Use base filename as default experiment name
        cfg["experiment_name"] = os.path.splitext(os.path.basename(path))[0]
    return cfg


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _plot_vi_convergence(
    convergence_trace: list, output_path: str
) -> None:
    """Plot delta (max Bellman error) over VI iterations."""
    iterations = [entry["iteration"] for entry in convergence_trace]
    deltas = [entry["delta"] for entry in convergence_trace]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(iterations, deltas, color="#2563EB", linewidth=2)
    ax.axhline(1e-8, color="#DC2626", linestyle="--", label="ε = 1e-8")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max |ΔV| (log scale)")
    ax.set_title("Value Iteration Convergence")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_ql_training(training_log: list, output_path: str) -> None:
    """Plot Q-Learning policy match % over episodes."""
    episodes = [entry["episode"] for entry in training_log]
    match_pct = [entry["policy_match_pct"] for entry in training_log]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(episodes, match_pct, color="#16A34A", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Policy Match vs VI (%)")
    ax.set_title("Q-Learning: Policy Convergence vs Optimal VI")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _resolve_mlflow_tracking_uri() -> str:
    """Return a writable MLflow tracking URI, with a local fallback."""
    uri = "sqlite:///mlflow.db"
    os.environ["MLFLOW_TRACKING_URI"] = uri
    return uri


def _simulate_policy_metrics(
    env: CommuteEnv,
    policy: np.ndarray,
    n_episodes: int = 1000,
    max_steps: int = 200,
    gamma: float = 0.90,
    seed: int = 2024,
) -> Dict[str, float]:
    """Simulate a policy and return average reward, commute time, wait penalty, and cost."""
    rng = np.random.default_rng(seed)
    R = env.get_reward_matrix()
    metrics = {
        "total_reward": 0.0,
        "total_cost": 0.0,
        "total_time": 0.0,
        "total_wait": 0.0,
        "count": 0,
    }

    for _ in range(n_episodes):
        state = int(rng.integers(0, len(env.STATES)))
        discount = 1.0
        for _ in range(max_steps):
            action = int(policy[state])
            components = env.compute_reward_components(state, action)
            metrics["total_reward"] += discount * components["reward"]
            metrics["total_cost"] += components["roundtrip_cost"]
            metrics["total_time"] += components["roundtrip_time"]
            metrics["total_wait"] += components["roundtrip_wait_time"]
            metrics["count"] += 1
            discount *= gamma
            probs = env.transition_matrix[state] / env.transition_matrix[state].sum()
            state = int(rng.choice(len(env.STATES), p=probs))

    avg_reward = metrics["total_reward"] / n_episodes
    avg_cost = metrics["total_cost"] / metrics["count"] if metrics["count"] else 0.0
    avg_time = metrics["total_time"] / metrics["count"] if metrics["count"] else 0.0
    avg_wait = metrics["total_wait"] / metrics["count"] if metrics["count"] else 0.0
    return {
        "average_reward": float(avg_reward),
        "average_transport_cost": float(avg_cost),
        "average_commute_time": float(avg_time),
        "average_wait_penalty": float(avg_wait),
    }


# ---------------------------------------------------------------------------
# VI experiment
# ---------------------------------------------------------------------------

def _run_vi_experiment(
    env: CommuteEnv,
    config: Dict[str, Any],
    results_dir: Path,
    run,
) -> None:
    agent = ValueIterationAgent(
        env=env,
        gamma=config.get("gamma", 0.90),
        epsilon=config.get("epsilon", 1e-8),
        max_iter=config.get("max_iter", 10000),
    )
    result = agent.train()
    validation = agent.validate_against_paper()
    sim_metrics = _simulate_policy_metrics(
        env,
        result["policy"],
        n_episodes=config.get("n_eval_episodes", 1000),
        max_steps=config.get("max_steps", 200),
        gamma=config.get("gamma", 0.90),
        seed=config.get("random_seed", 2024),
    )

    mlflow.log_metrics({
        "iterations": float(result["iterations"]),
        "convergence_delta": float(result["convergence_trace"][-1]["delta"]),
        "policy_match_vs_paper": 1.0 if validation["policy_match"] else 0.0,
        "v_star_match_vs_paper": 1.0 if validation["v_star_match"] else 0.0,
        "v_star_mean": float(np.mean(result["V_star"])),
        "average_reward": float(sim_metrics["average_reward"]),
        "average_commute_time": float(sim_metrics["average_commute_time"]),
        "average_transport_cost": float(sim_metrics["average_transport_cost"]),
        "average_wait_penalty": float(sim_metrics["average_wait_penalty"]),
    })

    policy_list = [
        {
            "state": env.state_label(s),
            "action": env.ACTIONS[result["policy"][s]],
            "v_star": float(result["V_star"][s]),
        }
        for s in range(len(env.STATES))
    ]
    policy_path = results_dir / "policy.json"
    with open(policy_path, "w") as f:
        json.dump(policy_list, f, indent=2)
    mlflow.log_artifact(str(policy_path))

    import pandas as pd
    vstar_df = pd.DataFrame(
        {
            "state": [env.state_label(s) for s in range(12)],
            "v_star": result["V_star"].tolist(),
            "paper_v_star": [PAPER_V_STAR[env.state_label(s)] for s in range(12)],
            "action": [env.ACTIONS[result["policy"][s]] for s in range(12)],
        }
    )
    vstar_path = results_dir / "v_star.csv"
    vstar_df.to_csv(vstar_path, index=False)
    mlflow.log_artifact(str(vstar_path))

    q_df = pd.DataFrame(
        agent.get_q_table(),
        index=[env.state_label(s) for s in range(12)],
        columns=env.ACTIONS,
    )
    qtable_path = results_dir / "q_table.csv"
    q_df.to_csv(qtable_path)
    mlflow.log_artifact(str(qtable_path))

    plot_path = results_dir / "convergence.png"
    _plot_vi_convergence(result["convergence_trace"], str(plot_path))
    mlflow.log_artifact(str(plot_path))

    config_used_path = results_dir / "config_used.yaml"
    with open(config_used_path, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    mlflow.log_artifact(str(config_used_path))

    evaluation_path = results_dir / "evaluation_report.json"
    evaluation_report = {
        "run_id": run.info.run_id,
        "algorithm": "value_iteration",
        "experiment_name": run.info.experiment_id,
        "config": config,
        "validation": validation,
        "simulation_metrics": sim_metrics,
    }
    with open(evaluation_path, "w") as f:
        json.dump(evaluation_report, f, indent=2)
    mlflow.log_artifact(str(evaluation_path))

    metrics_path = results_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "run_id": run.info.run_id,
                "algorithm": "value_iteration",
                "gamma": config.get("gamma", 0.90),
                "beta": config.get("beta", env.beta),
                "epsilon": config.get("epsilon", 1e-8),
                "seed": config.get("random_seed", 2024),
                "iterations": result["iterations"],
                "convergence_delta": float(result["convergence_trace"][-1]["delta"]),
                "average_reward": float(sim_metrics["average_reward"]),
                "average_commute_time": float(sim_metrics["average_commute_time"]),
                "average_transport_cost": float(sim_metrics["average_transport_cost"]),
                "average_wait_penalty": float(sim_metrics["average_wait_penalty"]),
                "timestamp": datetime.now().isoformat(),
            },
            f,
            indent=2,
        )
    mlflow.log_artifact(str(metrics_path))

    print(f"[INFO] Policy saved -> {policy_path}")
    print("[ARTIFACT] Saved v_star.csv")
    print("[ARTIFACT] Saved q_table.csv")
    print("[ARTIFACT] Saved convergence plot")
    print("[ARTIFACT] Saved config_used.yaml")
    print("[ARTIFACT] Saved evaluation_report.json")
    print("[ARTIFACT] Saved metrics.json")

    return float(sim_metrics["average_reward"]), str(policy_path)


# ---------------------------------------------------------------------------
# Q-Learning experiment
# ---------------------------------------------------------------------------

def _run_ql_experiment(
    env: CommuteEnv,
    config: Dict[str, Any],
    results_dir: Path,
    run,
) -> None:
    agent = QLearningAgent(
        env=env,
        alpha=config.get("learning_rate", 0.1),
        gamma=config.get("gamma", 0.90),
        epsilon=config.get("epsilon_start", 0.3),
        epsilon_min=config.get("epsilon_min", 0.01),
        epsilon_decay=config.get("epsilon_decay", 0.9995),
        episodes=config.get("episodes", 50000),
        seed=config.get("random_seed", 42),
        log_interval=config.get("log_interval", 1000),
    )
    result = agent.train()
    sim_metrics = _simulate_policy_metrics(
        env,
        result["policy"],
        n_episodes=config.get("n_eval_episodes", 1000),
        max_steps=config.get("max_steps", 200),
        gamma=config.get("gamma", 0.90),
        seed=config.get("random_seed", 42),
    )

    for entry in result["training_log"]:
        mlflow.log_metrics(
            {
                "policy_match_pct": entry["policy_match_pct"],
                "episode_reward": entry["avg_reward"],
                "epsilon": entry["epsilon"],
            },
            step=entry["episode"],
        )

    final_log = result["training_log"][-1] if result["training_log"] else {}
    mlflow.log_metrics({
        "final_policy_match": result["final_policy_match"],
        "final_avg_reward": final_log.get("avg_reward", 0.0),
        "episodes": float(config.get("episodes", 50000)),
        "average_reward": float(sim_metrics["average_reward"]),
        "average_commute_time": float(sim_metrics["average_commute_time"]),
        "average_transport_cost": float(sim_metrics["average_transport_cost"]),
        "average_wait_penalty": float(sim_metrics["average_wait_penalty"]),
    })

    policy_list = [
        {
            "state": env.state_label(s),
            "action": env.ACTIONS[result["policy"][s]],
        }
        for s in range(len(env.STATES))
    ]
    policy_path = results_dir / "policy.json"
    with open(policy_path, "w") as f:
        json.dump(policy_list, f, indent=2)
    mlflow.log_artifact(str(policy_path))

    import pandas as pd
    q_df = pd.DataFrame(
        result["Q_table"],
        index=[env.state_label(s) for s in range(12)],
        columns=env.ACTIONS,
    )
    qtable_path = results_dir / "q_table.csv"
    q_df.to_csv(qtable_path)
    mlflow.log_artifact(str(qtable_path))

    training_log_path = results_dir / "training_log.json"
    with open(training_log_path, "w") as f:
        json.dump(result["training_log"], f, indent=2)
    mlflow.log_artifact(str(training_log_path))

    plot_path = results_dir / "training_curve.png"
    _plot_ql_training(result["training_log"], str(plot_path))
    mlflow.log_artifact(str(plot_path))

    config_used_path = results_dir / "config_used.yaml"
    with open(config_used_path, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    mlflow.log_artifact(str(config_used_path))

    evaluation_path = results_dir / "evaluation_report.json"
    evaluation_report = {
        "run_id": run.info.run_id,
        "algorithm": "q_learning",
        "experiment_name": run.info.experiment_id,
        "config": config,
        "final_policy_match": result["final_policy_match"],
        "simulation_metrics": sim_metrics,
    }
    with open(evaluation_path, "w") as f:
        json.dump(evaluation_report, f, indent=2)
    mlflow.log_artifact(str(evaluation_path))

    metrics_path = results_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "run_id": run.info.run_id,
                "algorithm": "q_learning",
                "gamma": config.get("gamma", 0.90),
                "beta": config.get("beta", env.beta),
                "epsilon_start": config.get("epsilon_start", 0.3),
                "epsilon_min": config.get("epsilon_min", 0.01),
                "seed": config.get("random_seed", 42),
                "episodes": config.get("episodes", 50000),
                "final_policy_match": result["final_policy_match"],
                "average_reward": float(sim_metrics["average_reward"]),
                "average_commute_time": float(sim_metrics["average_commute_time"]),
                "average_transport_cost": float(sim_metrics["average_transport_cost"]),
                "average_wait_penalty": float(sim_metrics["average_wait_penalty"]),
                "timestamp": datetime.now().isoformat(),
            },
            f,
            indent=2,
        )
    mlflow.log_artifact(str(metrics_path))

    print(f"[INFO] Policy saved -> {policy_path}")
    print("[ARTIFACT] Saved q_table.csv")
    print("[ARTIFACT] Saved training_log.json")
    print("[ARTIFACT] Saved training_curve.png")
    print("[ARTIFACT] Saved config_used.yaml")
    print("[ARTIFACT] Saved evaluation_report.json")
    print("[ARTIFACT] Saved metrics.json")

    return float(sim_metrics["average_reward"]), str(policy_path)


# ---------------------------------------------------------------------------
# Fixed policy experiment
# ---------------------------------------------------------------------------

def _run_baseline_experiment(
    env: CommuteEnv,
    config: Dict[str, Any],
    results_dir: Path,
    run,
) -> None:
    mode = config.get("mode", "always_metro")
    agent = FixedPolicyAgent(env=env, mode=mode)
    eval_result = agent.evaluate(
        n_episodes=config.get("n_eval_episodes", 1000),
        gamma=config.get("gamma", 0.90),
        seed=config.get("random_seed", 0),
    )
    sim_metrics = _simulate_policy_metrics(
        env,
        agent.policy_array,
        n_episodes=config.get("n_eval_episodes", 1000),
        max_steps=config.get("max_steps", 200),
        gamma=config.get("gamma", 0.90),
        seed=config.get("random_seed", 0),
    )

    mlflow.log_metrics({
        "avg_reward": eval_result["avg_reward"],
        "std_reward": eval_result["std_reward"],
        "n_eval_episodes": float(config.get("n_eval_episodes", 1000)),
        "average_commute_time": float(sim_metrics["average_commute_time"]),
        "average_transport_cost": float(sim_metrics["average_transport_cost"]),
        "average_wait_penalty": float(sim_metrics["average_wait_penalty"]),
    })

    policy_list = [
        {"state": label, "action": action}
        for label, action in agent.get_policy_as_dict().items()
    ]
    policy_path = results_dir / "policy.json"
    with open(policy_path, "w") as f:
        json.dump(policy_list, f, indent=2)
    mlflow.log_artifact(str(policy_path))

    config_used_path = results_dir / "config_used.yaml"
    with open(config_used_path, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    mlflow.log_artifact(str(config_used_path))

    evaluation_path = results_dir / "evaluation_report.json"
    evaluation_report = {
        "run_id": run.info.run_id,
        "algorithm": "fixed_policy",
        "mode": mode,
        "config": config,
        "evaluation": eval_result,
        "simulation_metrics": sim_metrics,
    }
    with open(evaluation_path, "w") as f:
        json.dump(evaluation_report, f, indent=2)
    mlflow.log_artifact(str(evaluation_path))

    metrics_path = results_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "run_id": run.info.run_id,
                "algorithm": "fixed_policy",
                "mode": mode,
                "gamma": config.get("gamma", 0.90),
                "seed": config.get("random_seed", 0),
                "n_eval_episodes": config.get("n_eval_episodes", 1000),
                "avg_reward": eval_result["avg_reward"],
                "std_reward": eval_result["std_reward"],
                "average_commute_time": float(sim_metrics["average_commute_time"]),
                "average_transport_cost": float(sim_metrics["average_transport_cost"]),
                "average_wait_penalty": float(sim_metrics["average_wait_penalty"]),
                "timestamp": datetime.now().isoformat(),
            },
            f,
            indent=2,
        )
    mlflow.log_artifact(str(metrics_path))

    print(f"[INFO] Policy saved -> {policy_path}")
    print("[ARTIFACT] Saved config_used.yaml")
    print("[ARTIFACT] Saved evaluation_report.json")
    print("[ARTIFACT] Saved metrics.json")

    return float(sim_metrics["average_reward"]), str(policy_path)


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment(config: Dict[str, Any], config_path: str = "") -> None:
    """
    Run a single training experiment with MLflow tracking.

    Args:
        config: Loaded configuration dictionary.
        config_path: Path to the original config YAML (for artifact logging).
    """
    experiment_name = config.get("experiment_name", "commute_mdp")
    agent_type = config.get("agent_type", "value_iteration")

    tracking_uri = _resolve_mlflow_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path("results") / f"{experiment_name}_{timestamp}"
    results_dir.mkdir(parents=True, exist_ok=True)

    env = CommuteEnv(
        seed=config.get("random_seed", 2024),
        alpha=config.get("alpha", 1.0),
        beta=config.get("beta", 3.0),
        distance_km=config.get("distance_km", 8.0),
    )

    episodes = config.get("episodes", config.get("max_iter", config.get("n_eval_episodes", "N/A")))
    seed = config.get("random_seed", 2024)
    
    print(f"{CYAN}{'=' * 60}")
    print("Training RL Agent for Urban Commute Optimization")
    print(f"{'=' * 60}{RESET}")
    print(f"Algorithm : {agent_type.replace('_', ' ').title()}")
    print(f"Config     : {config_path}")
    print(f"Episodes   : {episodes}")
    print(f"Seed       : {seed}")
    print(f"{CYAN}{'=' * 60}{RESET}\n")
    print(f"Experiment Version : {config.get('version', 'v1')}\n")

    start_time = time.time()

    with mlflow.start_run() as run:
        print(f"[MLFLOW] Run ID: {run.info.run_id}")
        print(f"[MLFLOW] Experiment: {experiment_name}")
        
        # Log all hyperparameters
        flat_params = {k: str(v) for k, v in config.items()}
        mlflow.log_params(flat_params)

        # Log config YAML artifact
        if config_path and os.path.exists(config_path):
            mlflow.log_artifact(config_path)

        if agent_type == "value_iteration":
            final_reward, policy_path = _run_vi_experiment(env, config, results_dir, run)
        elif agent_type == "q_learning":
            final_reward, policy_path = _run_ql_experiment(env, config, results_dir, run)
        elif agent_type == "fixed_policy":
            final_reward, policy_path = _run_baseline_experiment(env, config, results_dir, run)
        else:
            raise ValueError(f"Unknown agent_type: '{agent_type}'")

        print("[MLFLOW] Metrics logged successfully")
        print("[MLFLOW] Artifacts logged successfully\n")

    elapsed_time = time.time() - start_time
    
    print(f"{CYAN}{'=' * 60}")
    print("Training Complete")
    print(f"{'=' * 60}{RESET}")
    print(f"Final Average Reward : {final_reward:.2f}")
    print(f"Best Policy Saved    : {policy_path}")
    print(f"Results Directory    : {results_dir}")
    print(f"Training Time        : {elapsed_time:.2f} seconds")
    print(f"{CYAN}{'=' * 60}{RESET}")
    
    tag_name = experiment_name.replace("_", "-")
    try:
        result = subprocess.run(["git", "tag"], capture_output=True, text=True)
        tags = result.stdout.splitlines()
        if tag_name not in tags:
            subprocess.run(["git", "tag", tag_name], check=True)
            print(f"\n[GIT] Created tag -> {GREEN}{tag_name}{RESET}")
        else:
            print(f"\n[GIT] Existing tag detected -> {YELLOW}{tag_name}{RESET}")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    if args.experiment_name:
        cfg["experiment_name"] = args.experiment_name
    run_experiment(cfg, config_path=args.config)
