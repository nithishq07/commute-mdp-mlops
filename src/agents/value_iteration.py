"""
Value Iteration Agent for Commute MDP.

Implements exact Bellman updates from scratch (no RL libraries).
Reproduces the paper's optimal policy and V* values:
  - gamma = 0.90
  - epsilon = 1e-8
  - Convergence in ~229 iterations
"""

import numpy as np
from typing import Dict, List, Any, Optional

from src.environment import CommuteEnv


# Known optimal policy from paper (Value Iteration, γ=0.90, ε=1e-8)
PAPER_OPTIMAL_POLICY: Dict[str, str] = {
    "LNL": "Bike",   "LNH": "Bike",  "LRL": "Metro", "LRH": "Bike",
    "MNL": "Metro",  "MNH": "Bike",  "MRL": "Metro", "MRH": "Metro",
    "HNL": "Metro",  "HNH": "Metro", "HRL": "Metro", "HRH": "Metro",
}

# Known optimal V* from paper
PAPER_V_STAR: Dict[str, float] = {
    "LNL": -2405.6153,  "LNH": -2417.5067,
    "LRL": -2429.4002,  "LRH": -2531.3901,
    "MNL": -2502.8949,  "MNH": -2513.2885,
    "MRL": -2430.4447,  "MRH": -2470.4602,
    "HNL": -2512.1054,  "HNH": -2483.5851,
    "HRL": -2467.5316,  "HRH": -2509.5316,
}


class ValueIterationAgent:
    """
    Value Iteration agent for infinite-horizon discounted MDP.

    Implements the Bellman optimality equation:
        V*(s) = max_a [ R(s,a) + γ · Σ_{s'} P(s'|s,a) · V*(s') ]

    Since the transition matrix is action-independent (state-only),
    the Q-value simplifies to:
        Q(s,a) = R(s,a) + γ · Σ_{s'} P(s'|s) · V(s')
    """

    def __init__(
        self,
        env: CommuteEnv,
        gamma: float = 0.90,
        epsilon: float = 1e-8,
        max_iter: int = 10000,
    ):
        """
        Initialize Value Iteration Agent.

        Args:
            env: CommuteEnv instance.
            gamma: Discount factor (default 0.90 per paper).
            epsilon: Convergence threshold (default 1e-8 per paper).
            max_iter: Maximum iterations guard.
        """
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.max_iter = max_iter

        self.n_states = len(env.STATES)
        self.n_actions = len(env.ACTIONS)

        # Results (populated after train())
        self.V: Optional[np.ndarray] = None
        self.policy: Optional[np.ndarray] = None
        self.Q: Optional[np.ndarray] = None
        self.iterations: int = 0
        self.convergence_trace: List[Dict[str, Any]] = []

    def train(self) -> Dict[str, Any]:
        """
        Run Value Iteration until convergence.

        Returns:
            dict with keys:
              - V_star (np.ndarray[12]): optimal values
              - policy (np.ndarray[12]): optimal action indices
              - iterations (int): number of sweeps to convergence
              - convergence_trace (list[dict]): per-iteration diagnostics
        """
        R = self.env.get_reward_matrix()          # shape (12, 6)
        P = self.env.TRANSITION_MATRIX             # shape (12, 12)

        # Pre-compute γ·P once — shape (12, 12)
        gamma_P = self.gamma * P

        V = np.zeros(self.n_states, dtype=np.float64)
        self.convergence_trace = []

        for iteration in range(1, self.max_iter + 1):
            # Q(s,a) = R(s,a) + γ · Σ_{s'} P(s'|s) · V(s')
            # expected_future[s] = Σ_{s'} P(s'|s) · V(s')  — shape (12,)
            expected_future = gamma_P @ V           # (12,)

            # Broadcast: Q[s,a] = R[s,a] + expected_future[s]
            Q = R + expected_future[:, np.newaxis]  # (12, 6)

            V_new = Q.max(axis=1)                   # (12,)
            delta = float(np.max(np.abs(V_new - V)))

            # Record trace
            self.convergence_trace.append({
                "iteration": iteration,
                "delta": delta,
                "values": V_new.copy().tolist(),
            })

            # Print iterative logs
            if iteration % 5 == 0 or iteration == 1 or delta < self.epsilon:
                print(f"Iter {iteration:03d}/{self.max_iter} | Delta: {delta:.6f} | Mean V: {float(np.mean(V_new)):.2f}")

            V = V_new

            if delta < self.epsilon:
                break

        # Final Q-table and greedy policy
        expected_future = gamma_P @ V
        Q = R + expected_future[:, np.newaxis]
        policy = Q.argmax(axis=1)

        self.V = V
        self.Q = Q
        self.policy = policy
        self.iterations = iteration

        return {
            "V_star": V,
            "policy": policy,
            "iterations": iteration,
            "convergence_trace": self.convergence_trace,
        }

    # ------------------------------------------------------------------ #
    #  Analysis helpers                                                     #
    # ------------------------------------------------------------------ #
    def get_q_table(self) -> np.ndarray:
        """
        Return the Q-value table (shape 12×6).

        Raises:
            RuntimeError: if train() has not been called.
        """
        if self.Q is None:
            raise RuntimeError("Call train() before get_q_table().")
        return self.Q

    def evaluate_policy(self, policy: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate a given policy by computing its Q-values.

        Args:
            policy: Array of action indices, shape (12,).

        Returns:
            dict with per-state Q-values and value-function estimates.
        """
        if self.Q is None:
            raise RuntimeError("Call train() before evaluate_policy().")

        result = {}
        for s in range(self.n_states):
            label = self.env.state_label(s)
            action_idx = int(policy[s])
            result[label] = {
                "action": self.env.ACTIONS[action_idx],
                "q_value": float(self.Q[s, action_idx]),
                "all_q_values": {
                    self.env.ACTIONS[a]: float(self.Q[s, a])
                    for a in range(self.n_actions)
                },
            }
        return result

    # ------------------------------------------------------------------ #
    #  Paper validation                                                     #
    # ------------------------------------------------------------------ #
    def validate_against_paper(
        self, v_tolerance: float = 0.01
    ) -> Dict[str, Any]:
        """
        Validate trained results against paper's known optimal values.

        Args:
            v_tolerance: Allowed absolute deviation in V* values.

        Returns:
            dict with {policy_match, v_star_match, per_state_details}.
        """
        if self.V is None or self.policy is None:
            raise RuntimeError("Call train() before validate_against_paper().")

        policy_match = True
        v_star_match = True
        per_state = {}

        for s in range(self.n_states):
            label = self.env.state_label(s)
            our_action = self.env.ACTIONS[self.policy[s]]
            paper_action = PAPER_OPTIMAL_POLICY[label]
            our_v = float(self.V[s])
            paper_v = PAPER_V_STAR[label]

            pol_ok = our_action == paper_action
            v_ok = abs(our_v - paper_v) <= v_tolerance

            if not pol_ok:
                policy_match = False
            if not v_ok:
                v_star_match = False

            per_state[label] = {
                "our_action": our_action,
                "paper_action": paper_action,
                "policy_match": pol_ok,
                "our_v_star": our_v,
                "paper_v_star": paper_v,
                "v_star_diff": abs(our_v - paper_v),
                "v_star_match": v_ok,
            }

        return {
            "policy_match": policy_match,
            "v_star_match": v_star_match,
            "per_state": per_state,
            "iterations": self.iterations,
        }
