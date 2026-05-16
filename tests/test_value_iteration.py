"""
Tests for ValueIterationAgent — convergence, policy accuracy, V* accuracy.

Run with: pytest tests/test_value_iteration.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment import CommuteEnv
from src.agents.value_iteration import (
    ValueIterationAgent,
    PAPER_OPTIMAL_POLICY,
    PAPER_V_STAR,
)


@pytest.fixture(scope="module")
def trained_agent():
    """Train VI agent once and share across all tests."""
    env = CommuteEnv(seed=2024)
    agent = ValueIterationAgent(env, gamma=0.90, epsilon=1e-8, max_iter=10000)
    agent.train()
    return agent


# ---------------------------------------------------------------------------
# 1. Convergence within 300 iterations
# ---------------------------------------------------------------------------

def test_convergence(trained_agent):
    assert trained_agent.iterations <= 300, (
        f"VI should converge within 300 iterations, took {trained_agent.iterations}"
    )
    assert trained_agent.iterations > 0, "iterations must be positive"


# ---------------------------------------------------------------------------
# 2. Policy matches paper exactly (all 12 states)
# ---------------------------------------------------------------------------

def test_policy_matches_paper(trained_agent):
    env = trained_agent.env
    mismatches = []
    for s in range(12):
        label = env.state_label(s)
        our_action = env.ACTIONS[trained_agent.policy[s]]
        paper_action = PAPER_OPTIMAL_POLICY[label]
        if our_action != paper_action:
            mismatches.append(
                f"  {label}: got '{our_action}', expected '{paper_action}'"
            )
    assert not mismatches, "Policy mismatches:\n" + "\n".join(mismatches)


# ---------------------------------------------------------------------------
# 3. V* values within 0.01 of paper values
# ---------------------------------------------------------------------------

def test_v_star_values(trained_agent):
    env = trained_agent.env
    errors = []
    for s in range(12):
        label = env.state_label(s)
        our_v = float(trained_agent.V[s])
        paper_v = PAPER_V_STAR[label]
        diff = abs(our_v - paper_v)
        if diff > 0.01:
            errors.append(
                f"  {label}: our={our_v:.4f}, paper={paper_v:.4f}, diff={diff:.6f}"
            )
    assert not errors, "V* value mismatches:\n" + "\n".join(errors)


# ---------------------------------------------------------------------------
# 4. V*(LNL) > V*(LRH)   [best state is strictly better than worst]
# ---------------------------------------------------------------------------

def test_v_star_ordering(trained_agent):
    env = trained_agent.env
    v_lnl = float(trained_agent.V[env.STATE_LABELS["LNL"]])
    v_lrh = float(trained_agent.V[env.STATE_LABELS["LRH"]])
    assert v_lnl > v_lrh, (
        f"Expected V*(LNL) > V*(LRH), got {v_lnl:.4f} <= {v_lrh:.4f}"
    )


# ---------------------------------------------------------------------------
# 5. Q-table shape
# ---------------------------------------------------------------------------

def test_q_table_shape(trained_agent):
    Q = trained_agent.get_q_table()
    assert Q.shape == (12, 6), f"Expected Q shape (12, 6), got {Q.shape}"


# ---------------------------------------------------------------------------
# 6. Bellman consistency: V*(s) ≈ max_a Q(s,a)
# ---------------------------------------------------------------------------

def test_bellman_consistency(trained_agent):
    Q = trained_agent.get_q_table()
    V = trained_agent.V
    env = trained_agent.env
    errors = []
    for s in range(12):
        label = env.state_label(s)
        max_q = float(Q[s].max())
        v_s = float(V[s])
        diff = abs(v_s - max_q)
        if diff > 1e-6:
            errors.append(
                f"  {label}: V*={v_s:.8f}, max_Q={max_q:.8f}, diff={diff:.2e}"
            )
    assert not errors, "Bellman consistency violations:\n" + "\n".join(errors)
