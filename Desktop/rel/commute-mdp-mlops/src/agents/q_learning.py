"""
Q-Learning Agent for Commute MDP.

Implements tabular epsilon-greedy Q-learning with:
  - Epsilon decay schedule
  - Per-episode logging vs VI optimal policy
  - Episode simulation utility
"""

import numpy as np
from typing import Dict, List, Any, Optional

from src.environment import CommuteEnv
from src.agents.value_iteration import PAPER_OPTIMAL_POLICY


class QLearningAgent:
    """
    Tabular Q-Learning agent with epsilon-greedy exploration.

    Learns Q(s, a) estimates through online interaction with CommuteEnv.
    Policy convergence is tracked against the known VI optimal policy.
    """

    def __init__(
        self,
        env: CommuteEnv,
        alpha: float = 0.1,
        gamma: float = 0.90,
        epsilon: float = 0.1,
        episodes: int = 50000,
        seed: int = 42,
        log_interval: int = 1000,
        max_steps_per_episode: int = 200,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.9995,
    ):
        """
        Initialize Q-Learning Agent.

        Args:
            env: CommuteEnv instance.
            alpha: Learning rate.
            gamma: Discount factor.
            epsilon: Initial exploration rate.
            episodes: Total training episodes.
            seed: Random seed for reproducibility.
            log_interval: Episodes between training log entries.
            max_steps_per_episode: Max steps before forced episode end.
            epsilon_min: Floor for epsilon decay.
            epsilon_decay: Multiplicative decay per episode.
        """
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.episodes = episodes
        self.seed = seed
        self.log_interval = log_interval
        self.max_steps = max_steps_per_episode

        self.n_states = len(env.STATES)
        self.n_actions = len(env.ACTIONS)

        # Build the VI optimal policy index lookup for comparison
        self._vi_policy_indices: np.ndarray = np.array([
            env.ACTION_IDX[PAPER_OPTIMAL_POLICY[env.IDX_TO_LABEL[s]]]
            for s in range(self.n_states)
        ], dtype=np.int32)

        # Results (populated after train())
        self.Q: Optional[np.ndarray] = None
        self.policy: Optional[np.ndarray] = None
        self.training_log: List[Dict[str, Any]] = []
        self.final_policy_match: float = 0.0

    # ------------------------------------------------------------------ #
    #  Training                                                             #
    # ------------------------------------------------------------------ #
    def train(self) -> Dict[str, Any]:
        """
        Run Q-Learning for self.episodes episodes.

        Returns:
            dict with keys:
              - Q_table (np.ndarray[12,6])
              - policy (np.ndarray[12])
              - training_log (list[dict])
              - final_policy_match (float): fraction of states matching VI
        """
        rng = np.random.default_rng(self.seed)
        Q = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        R = self.env.get_reward_matrix()
        P = self.env.TRANSITION_MATRIX
        epsilon = self.epsilon_start
        self.training_log = []

        for ep in range(1, self.episodes + 1):
            state = int(rng.integers(0, self.n_states))
            start_state_label = self.env.IDX_TO_LABEL[state]
            traffic_char = start_state_label[0]
            traffic = "Low" if traffic_char == "L" else "Medium" if traffic_char == "M" else "High"
            
            ep_reward = 0.0
            discount = 1.0

            for _ in range(self.max_steps):
                # Epsilon-greedy action selection
                if rng.random() < epsilon:
                    action = int(rng.integers(0, self.n_actions))
                else:
                    action = int(np.argmax(Q[state]))

                # Transition (action-independent)
                probs = P[state] / P[state].sum()
                next_state = int(rng.choice(self.n_states, p=probs))
                reward = R[state, action]

                # Q-update
                best_next = float(np.max(Q[next_state]))
                td_error = reward + self.gamma * best_next - Q[state, action]
                Q[state, action] += self.alpha * td_error

                ep_reward += discount * reward
                discount *= self.gamma
                state = next_state

            # Decay epsilon
            epsilon = max(self.epsilon_min, epsilon * self.epsilon_decay)

            if ep % self.log_interval == 0:
                greedy_policy = Q.argmax(axis=1)
                match_pct = float(
                    np.mean(greedy_policy == self._vi_policy_indices)
                ) * 100.0
                print(f"Ep {ep:05d}/{self.episodes} | Reward: {ep_reward:7.2f} | Epsilon: {epsilon:.3f} | Traffic: {traffic} | Match vs VI: {match_pct:5.1f}%")
                self.training_log.append({
                    "episode": ep,
                    "avg_reward": ep_reward,
                    "policy_match_pct": match_pct,
                    "epsilon": epsilon,
                })

        # Final policy
        final_policy = Q.argmax(axis=1)
        self.final_policy_match = float(
            np.mean(final_policy == self._vi_policy_indices)
        ) * 100.0

        self.Q = Q
        self.policy = final_policy

        return {
            "Q_table": Q,
            "policy": final_policy,
            "training_log": self.training_log,
            "final_policy_match": self.final_policy_match,
        }

    # ------------------------------------------------------------------ #
    #  Episode simulation                                                   #
    # ------------------------------------------------------------------ #
    def simulate_episode(
        self,
        policy: np.ndarray,
        start_state: Optional[int] = None,
        max_steps: int = 200,
        seed: Optional[int] = None,
    ) -> float:
        """
        Simulate one episode following the given policy.

        Args:
            policy: Array of action indices per state, shape (12,).
            start_state: Starting state index (random if None).
            max_steps: Maximum steps to simulate.
            seed: Optional random seed for this episode.

        Returns:
            Total discounted reward for the episode.
        """
        rng = np.random.default_rng(seed)
        R = self.env.get_reward_matrix()
        P = self.env.TRANSITION_MATRIX

        state = int(rng.integers(0, self.n_states)) if start_state is None else start_state
        total_reward = 0.0
        discount = 1.0

        for _ in range(max_steps):
            action = int(policy[state])
            reward = R[state, action]
            total_reward += discount * reward
            probs = P[state] / P[state].sum()
            next_state = int(rng.choice(self.n_states, p=probs))
            discount *= self.gamma
            state = next_state

        return total_reward

    def get_policy_as_dict(self) -> Dict[str, str]:
        """Return greedy policy as {state_label: action_name} dict."""
        if self.policy is None:
            raise RuntimeError("Call train() before get_policy_as_dict().")
        return {
            self.env.IDX_TO_LABEL[s]: self.env.ACTIONS[self.policy[s]]
            for s in range(self.n_states)
        }
