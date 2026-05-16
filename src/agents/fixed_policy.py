"""
Fixed Policy Baseline Agent for Commute MDP.

Provides three deterministic baselines:
  - always_metro: use Metro for every state
  - always_bike: use Bike for every state
  - random: uniformly random action per state (fixed at init)
"""

import numpy as np
from typing import Dict, Any, Optional

from src.environment import CommuteEnv


class FixedPolicyAgent:
    """
    Baseline agent with a fixed (non-learned) policy.

    Supports three modes: always_metro, always_bike, random.
    Used to benchmark VI and Q-Learning against naive strategies.
    """

    VALID_MODES = {"always_metro", "always_bike", "random"}

    def __init__(
        self,
        env: CommuteEnv,
        mode: str = "always_metro",
        seed: int = 0,
    ):
        """
        Initialize Fixed Policy Agent.

        Args:
            env: CommuteEnv instance.
            mode: Policy mode — one of always_metro, always_bike, random.
            seed: Random seed (used only for random mode).

        Raises:
            ValueError: If mode is not recognised.
        """
        if mode not in self.VALID_MODES:
            raise ValueError(
                f"mode must be one of {self.VALID_MODES}, got '{mode}'"
            )
        self.env = env
        self.mode = mode
        self.n_states = len(env.STATES)
        self.n_actions = len(env.ACTIONS)

        # Build fixed policy mapping state_idx → action_idx
        metro_idx = env.ACTION_IDX["Metro"]
        bike_idx = env.ACTION_IDX["Bike"]

        rng = np.random.default_rng(seed)

        if mode == "always_metro":
            self.policy: Dict[int, int] = {s: metro_idx for s in range(self.n_states)}
        elif mode == "always_bike":
            self.policy = {s: bike_idx for s in range(self.n_states)}
        else:  # random — fix at init so policy is deterministic
            self.policy = {
                s: int(rng.integers(0, self.n_actions))
                for s in range(self.n_states)
            }

        # Numpy array version for fast indexing
        self.policy_array = np.array(
            [self.policy[s] for s in range(self.n_states)], dtype=np.int32
        )

    def evaluate(
        self,
        n_episodes: int = 1000,
        max_steps: int = 200,
        seed: Optional[int] = None,
        gamma: float = 0.90,
    ) -> Dict[str, Any]:
        """
        Monte Carlo evaluation of the fixed policy.

        Args:
            n_episodes: Number of simulation episodes.
            max_steps: Steps per episode.
            seed: Random seed for reproducibility.
            gamma: Discount factor.

        Returns:
            dict with avg_reward, std_reward, per_state_rewards.
        """
        rng = np.random.default_rng(seed)
        R = self.env.get_reward_matrix()
        P = self.env.TRANSITION_MATRIX

        episode_rewards = np.zeros(n_episodes, dtype=np.float64)
        per_state_totals: Dict[int, list] = {s: [] for s in range(self.n_states)}

        for ep in range(n_episodes):
            state = int(rng.integers(0, self.n_states))
            total = 0.0
            discount = 1.0

            for _ in range(max_steps):
                action = self.policy[state]
                reward = R[state, action]
                total += discount * reward
                probs = P[state] / P[state].sum()
                next_state = int(rng.choice(self.n_states, p=probs))
                discount *= gamma
                per_state_totals[state].append(reward)
                state = next_state

            episode_rewards[ep] = total

        per_state_rewards = {
            self.env.IDX_TO_LABEL[s]: float(np.mean(v)) if v else 0.0
            for s, v in per_state_totals.items()
        }

        return {
            "avg_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards)),
            "per_state_rewards": per_state_rewards,
            "episode_rewards": episode_rewards.tolist(),
            "mode": self.mode,
        }

    def get_policy_as_dict(self) -> Dict[str, str]:
        """Return policy as {state_label: action_name} dict."""
        return {
            self.env.IDX_TO_LABEL[s]: self.env.ACTIONS[a]
            for s, a in self.policy.items()
        }
