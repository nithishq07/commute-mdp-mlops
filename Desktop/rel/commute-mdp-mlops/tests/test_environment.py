"""
Tests for CommuteEnv — environment sanity and reward accuracy.

Run with: pytest tests/test_environment.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment import CommuteEnv


@pytest.fixture
def env():
    return CommuteEnv(seed=0)


# ---------------------------------------------------------------------------
# 1. State count
# ---------------------------------------------------------------------------

def test_state_count(env):
    assert len(env.STATES) == 12, "Expected exactly 12 MDP states."


# ---------------------------------------------------------------------------
# 2. Action count
# ---------------------------------------------------------------------------

def test_action_count(env):
    assert len(env.ACTIONS) == 6, "Expected exactly 6 actions."


# ---------------------------------------------------------------------------
# 3. Transition rows sum to one
# ---------------------------------------------------------------------------

def test_transition_rows_sum_to_one(env):
    row_sums = env.TRANSITION_MATRIX.sum(axis=1)
    for i, s in enumerate(row_sums):
        assert abs(s - 1.0) < 1e-6, (
            f"Transition row {i} ({env.state_label(i)}) sums to {s:.8f}, expected 1.0"
        )


# ---------------------------------------------------------------------------
# 4. Known reward values (paper Table 7)
#
#  R(LNL, Bike):
#    one-way cost = 18, time = 28 (Low traffic)
#    round-trip: cost=36, time=56
#    R = -(1*36 + 3*56) = -(36 + 168) = -204  ✓
#
#  R(HNL, Metro):
#    one-way cost = 40, time = 24 + 3(wait_low) = 27
#    round-trip: cost=80, time=54
#    R = -(1*80 + 3*54) = -(80 + 162) = -242  ✓
#
#  R(HRH, Walk):
#    one-way cost = 0, time = 105 + 15(rain) = 120 (no wait)
#    round-trip: cost=0, time=240
#    R = -(0 + 3*240) = -720  ✓
# ---------------------------------------------------------------------------

def test_reward_known_states(env):
    """Verify exact reward values from paper Table 7."""
    LNL = env.STATE_LABELS["LNL"]
    bike = env.ACTION_IDX["Bike"]
    assert env.compute_reward(LNL, bike) == pytest.approx(-204.0, abs=1e-6), (
        "R(LNL, Bike) should be -204.0"
    )

    HNL = env.STATE_LABELS["HNL"]
    metro = env.ACTION_IDX["Metro"]
    assert env.compute_reward(HNL, metro) == pytest.approx(-242.0, abs=1e-6), (
        "R(HNL, Metro) should be -242.0"
    )

    HRH = env.STATE_LABELS["HRH"]
    walk = env.ACTION_IDX["Walk"]
    assert env.compute_reward(HRH, walk) == pytest.approx(-720.0, abs=1e-6), (
        "R(HRH, Walk) should be -720.0"
    )


# ---------------------------------------------------------------------------
# 5. Metro traffic independence
# ---------------------------------------------------------------------------

def test_metro_traffic_independence(env):
    """Metro travel time is constant across Low/Medium/High traffic states."""
    metro = env.ACTION_IDX["Metro"]
    # Use Normal/Low waiting states for each traffic level: LNL, MNL, HNL
    lnl_r = env.compute_reward(env.STATE_LABELS["LNL"], metro)
    mnl_r = env.compute_reward(env.STATE_LABELS["MNL"], metro)
    hnl_r = env.compute_reward(env.STATE_LABELS["HNL"], metro)
    assert lnl_r == pytest.approx(mnl_r, abs=1e-6), "Metro reward should not vary with traffic (LNL vs MNL)"
    assert mnl_r == pytest.approx(hnl_r, abs=1e-6), "Metro reward should not vary with traffic (MNL vs HNL)"


# ---------------------------------------------------------------------------
# 6. Reward matrix shape
# ---------------------------------------------------------------------------

def test_reward_matrix_shape(env):
    R = env.get_reward_matrix()
    assert R.shape == (12, 6), f"Expected shape (12, 6), got {R.shape}"


# ---------------------------------------------------------------------------
# 7. step() always returns valid state index
# ---------------------------------------------------------------------------

def test_step_valid_transition(env):
    """step() must always return a state in [0, 11]."""
    rng_env = CommuteEnv(seed=123)
    for state in range(12):
        for action in range(6):
            for _ in range(20):
                next_s = rng_env.step(state, action)
                assert 0 <= next_s <= 11, (
                    f"step({state}, {action}) returned invalid state {next_s}"
                )


def test_stationary_distribution(env):
    pi = env.get_stationary_distribution()
    assert pi.shape == (12,)
    assert abs(pi.sum() - 1.0) < 1e-8
    assert np.all(pi >= 0.0)


def test_reward_components_alpha_beta():
    env2 = CommuteEnv(seed=0, alpha=2.0, beta=5.0)
    idx = env2.STATE_LABELS["LNL"]
    action = env2.ACTION_IDX["Bike"]
    components = env2.compute_reward_components(idx, action)
    assert components["roundtrip_cost"] == 36.0
    assert components["roundtrip_time"] == 56.0
    expected = -(2.0 * 36.0 + 5.0 * 56.0)
    assert components["reward"] == pytest.approx(expected)
