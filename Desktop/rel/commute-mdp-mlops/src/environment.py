"""
CommuteEnv: MDP environment for Urban Commute Optimization.

Models an infinite-horizon discounted MDP for daily Home→College commute
mode-selection under a stochastic environment (Traffic × Climate × Waiting).

Reference: Khani 2018, alpha=1, beta=3 (cost per ₹, time per minute).
"""

import numpy as np
from typing import Tuple, List, Dict, Optional


class CommuteEnv:
    """
    Markov Decision Process environment for commute mode selection.

    State space: 12 states — (Traffic, Climate, Waiting)
        Traffic ∈ {Low, Medium, High}
        Climate ∈ {Normal, Raining}
        Waiting ∈ {Low, High}

    Action space: 6 actions — Walk, Bike, Auto, Bus, Metro, Car
    """

    # ------------------------------------------------------------------ #
    #  State space                                                          #
    # ------------------------------------------------------------------ #
    STATES: List[Tuple[str, str, str]] = [
        ("Low",    "Normal",  "Low"),   # 0  LNL
        ("Low",    "Normal",  "High"),  # 1  LNH
        ("Low",    "Raining", "Low"),   # 2  LRL
        ("Low",    "Raining", "High"),  # 3  LRH
        ("Medium", "Normal",  "Low"),   # 4  MNL
        ("Medium", "Normal",  "High"),  # 5  MNH
        ("Medium", "Raining", "Low"),   # 6  MRL
        ("Medium", "Raining", "High"),  # 7  MRH
        ("High",   "Normal",  "Low"),   # 8  HNL
        ("High",   "Normal",  "High"),  # 9  HNH
        ("High",   "Raining", "Low"),   # 10 HRL
        ("High",   "Raining", "High"),  # 11 HRH
    ]

    STATE_LABELS: Dict[str, int] = {
        "LNL": 0, "LNH": 1, "LRL": 2, "LRH": 3,
        "MNL": 4, "MNH": 5, "MRL": 6, "MRH": 7,
        "HNL": 8, "HNH": 9, "HRL": 10, "HRH": 11,
    }

    IDX_TO_LABEL: Dict[int, str] = {v: k for k, v in STATE_LABELS.items()}

    # ------------------------------------------------------------------ #
    #  Action space                                                         #
    # ------------------------------------------------------------------ #
    ACTIONS: List[str] = ["Walk", "Bike", "Auto", "Bus", "Metro", "Car"]
    ACTION_IDX: Dict[str, int] = {a: i for i, a in enumerate(ACTIONS)}

    # ------------------------------------------------------------------ #
    #  Reward parameters (Khani 2018)                                       #
    # ------------------------------------------------------------------ #
    ALPHA: float = 1.0   # weight on cost
    BETA: float = 3.0    # weight on time (per minute)

    # ------------------------------------------------------------------ #
    #  Transport mode parameters (one-way, 8 km)                           #
    # MODE: [base_cost, time_low, time_med, time_high,
    #        rain_dt, rain_dc, wait_low, wait_high]                        #
    # ------------------------------------------------------------------ #
    MODE_PARAMS: Dict[str, Dict] = {
        "Walk":  {"base_cost":   0, "time": [96, 100, 105], "rain_dt": 15, "rain_dc":  0, "wait": [0,  0]},
        "Bike":  {"base_cost":  18, "time": [28,  40,  58], "rain_dt": 10, "rain_dc":  0, "wait": [0,  0]},
        "Auto":  {"base_cost":  90, "time": [22,  33,  50], "rain_dt":  5, "rain_dc": 12, "wait": [5, 18]},
        "Bus":   {"base_cost":  22, "time": [35,  50,  68], "rain_dt":  8, "rain_dc":  0, "wait": [8, 22]},
        "Metro": {"base_cost":  40, "time": [24,  24,  24], "rain_dt":  0, "rain_dc":  0, "wait": [3, 10]},
        "Car":   {"base_cost": 130, "time": [20,  30,  45], "rain_dt":  4, "rain_dc":  0, "wait": [0,  0]},
    }

    # Modes that have waiting time
    WAITING_MODES: set = {"Auto", "Bus", "Metro"}

    # Traffic level → time index
    TRAFFIC_IDX: Dict[str, int] = {"Low": 0, "Medium": 1, "High": 2}

    # ------------------------------------------------------------------ #
    #  Empirical transition probability matrix (25-day dataset, seed=2024) #
    #  Rows = from-state, Cols = to-state                                   #
    #  Order: LNL LNH LRL LRH MNL MNH MRL MRH HNL HNH HRL HRH            #
    # ------------------------------------------------------------------ #
    TRANSITION_MATRIX: np.ndarray = np.array([
        # LNL    LNH    LRL    LRH    MNL    MNH    MRL    MRH    HNL    HNH    HRL    HRH
        [1/4, 1/4, 0.0, 1/4, 0.0, 0.0, 1/4, 0.0, 0.0, 0.0, 0.0, 0.0],  # LNL
        [1/2, 0.0, 0.0, 0.0, 0.0, 1/2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # LNH
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # LRL
        [0.0, 0.0, 0.0, 1/3, 0.0, 2/3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # LRH
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # MNL
        [0.0, 1/5, 0.0, 0.0, 1/5, 1/5, 0.0, 0.0, 1/5, 1/5, 0.0, 0.0],  # MNH
        [2/3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1/3, 0.0, 0.0],  # MRL
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # MRH
        [0.0, 0.0, 0.0, 1/2, 0.0, 1/2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # HNL
        [0.0, 1/2, 0.0, 0.0, 0.0, 0.0, 0.0, 1/2, 0.0, 0.0, 0.0, 0.0],  # HNH
        [1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12],  # HRL
        [1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12],  # HRH
    ], dtype=np.float64)

    def __init__(
        self,
        seed: Optional[int] = None,
        alpha: float = 1.0,
        beta: float = 3.0,
        distance_km: float = 8.0,
        transition_matrix: Optional[np.ndarray] = None,
    ):
        """
        Initialize the CommuteEnv.

        Args:
            seed: Random seed for reproducibility.
            alpha: Weight on monetary cost.
            beta: Weight on travel time.
            distance_km: One-way commute distance in kilometers.
            transition_matrix: Optional custom transition matrix.
        """
        self.rng = np.random.default_rng(seed)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.distance_km = float(distance_km)
        self._reward_matrix: Optional[np.ndarray] = None
        self._current_state: int = 0
        self._custom_transition_matrix = transition_matrix

    # ------------------------------------------------------------------ #
    #  Core reward computation                                              #
    # ------------------------------------------------------------------ #
    def compute_reward(self, state_idx: int, action_idx: int) -> float:
        """
        Compute R(s, a) = -(alpha * total_cost + beta * total_time).

        Uses the full round-trip cost/time model including rain surcharges
        and waiting times. All values are doubled for round-trip.

        Args:
            state_idx: State index 0-11.
            action_idx: Action index 0-5.

        Returns:
            Scalar reward (always <= 0).
        """
        components = self.compute_reward_components(state_idx, action_idx)
        return components["reward"]

    def compute_reward_components(self, state_idx: int, action_idx: int) -> Dict[str, float]:
        """
        Compute round-trip reward breakdown for a specific state-action pair.

        Returns a dictionary with reward, roundtrip_cost, roundtrip_time,
        and roundtrip_wait_time.
        """
        traffic, climate, waiting = self.STATES[state_idx]
        action_name = self.ACTIONS[action_idx]
        params = self.MODE_PARAMS[action_name]

        base_cost = float(params["base_cost"])
        traffic_i = self.TRAFFIC_IDX[traffic]
        base_time = float(params["time"][traffic_i])

        rain_dt = float(params["rain_dt"]) if climate == "Raining" else 0.0
        rain_dc = float(params["rain_dc"]) if climate == "Raining" else 0.0

        wait_time = 0.0
        if action_name in self.WAITING_MODES:
            wait_idx = 0 if waiting == "Low" else 1
            wait_time = float(params["wait"][wait_idx])

        one_way_cost = base_cost + rain_dc
        one_way_time = base_time + rain_dt + wait_time

        total_cost = 2.0 * one_way_cost
        total_time = 2.0 * one_way_time
        total_wait = 2.0 * wait_time

        reward = -(self.alpha * total_cost + self.beta * total_time)

        return {
            "reward": reward,
            "roundtrip_cost": total_cost,
            "roundtrip_time": total_time,
            "roundtrip_wait_time": total_wait,
        }

    @property
    def transition_matrix(self) -> np.ndarray:
        """Transition matrix used by this environment instance."""
        if self._custom_transition_matrix is None:
            return self.TRANSITION_MATRIX
        return self._custom_transition_matrix

    def get_reward_matrix(self) -> np.ndarray:
        """
        Compute and return R[12×6] reward matrix for all state-action pairs.

        Returns:
            numpy array of shape (12, 6), dtype float64.
        """
        if self._reward_matrix is None:
            R = np.zeros((12, 6), dtype=np.float64)
            for s in range(12):
                for a in range(6):
                    R[s, a] = self.compute_reward(s, a)
            self._reward_matrix = R
        return self._reward_matrix

    @property
    def reward_matrix(self) -> np.ndarray:
        """Cached reward matrix property."""
        return self.get_reward_matrix()

    # ------------------------------------------------------------------ #
    #  Environment dynamics                                                 #
    # ------------------------------------------------------------------ #
    def step(self, state: int, action: int) -> int:  # noqa: ARG002
        """
        Sample next state from transition distribution P(·|state).

        Note: In this MDP the transition is state-only (action-independent).

        Args:
            state: Current state index.
            action: Action index (unused in state-only transitions).

        Returns:
            next_state: Sampled next state index in [0, 11].
        """
        probs = self.transition_matrix[state]
        probs = probs / probs.sum()
        next_state = int(self.rng.choice(len(self.STATES), p=probs))
        self._current_state = next_state
        return next_state

    def reset(self) -> int:
        """
        Reset environment to a random initial state.

        Returns:
            Random state index in [0, 11].
        """
        self._current_state = int(self.rng.integers(0, 12))
        return self._current_state

    # ------------------------------------------------------------------ #
    #  Utility helpers                                                      #
    # ------------------------------------------------------------------ #
    def state_label(self, state_idx: int) -> str:
        """Return the string label (e.g., 'LNL') for a state index."""
        return self.IDX_TO_LABEL[state_idx]

    def label_to_state(self, label: str) -> int:
        """Return the state index for a string label."""
        return self.STATE_LABELS[label]

    def state_description(self, state_idx: int) -> str:
        """Return a human-readable description of a state."""
        traffic, climate, waiting = self.STATES[state_idx]
        label = self.state_label(state_idx)
        return (
            f"{label}: Traffic={traffic}, Climate={climate}, Waiting={waiting}"
        )

    def get_stationary_distribution(self, tol: float = 1e-12, max_iter: int = 10000) -> np.ndarray:
        """Estimate the stationary distribution of the state transition matrix."""
        pi = np.full(len(self.STATES), 1.0 / len(self.STATES), dtype=np.float64)
        P = self.transition_matrix
        for _ in range(max_iter):
            pi_next = pi @ P
            if np.max(np.abs(pi_next - pi)) < tol:
                return pi_next
            pi = pi_next
        return pi

    def __repr__(self) -> str:
        return (
            f"CommuteEnv(states={len(self.STATES)}, "
            f"actions={len(self.ACTIONS)}, "
            f"alpha={self.alpha}, beta={self.beta}, "
            f"distance_km={self.distance_km})"
        )
