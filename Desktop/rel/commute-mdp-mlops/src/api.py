"""
FastAPI REST API for Commute MDP inference.

Pre-computes the Value Iteration policy at startup and serves it
through stateless endpoints. No file I/O per request.

Endpoints:
    GET  /health       — service health check
    GET  /states       — list all 12 MDP states
    GET  /policy       — full optimal policy table
    POST /predict      — recommend commute mode for given conditions
    POST /simulate     — simulate trajectory from a given state
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment import CommuteEnv
from src.agents.value_iteration import ValueIterationAgent, PAPER_V_STAR

# ---------------------------------------------------------------------------
# App initialisation
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    env = CommuteEnv(seed=2024)
    agent = ValueIterationAgent(env, gamma=0.90, epsilon=1e-8, max_iter=10000)
    result = agent.train()

    _cache["env"] = env
    _cache["agent"] = agent
    _cache["V_star"] = result["V_star"]
    _cache["policy"] = result["policy"]
    _cache["Q"] = agent.get_q_table()
    yield

app = FastAPI(
    title="Commute MDP Inference API",
    description=(
        "Optimal commute mode recommendation via Value Iteration "
        "on an infinite-horizon discounted MDP (γ=0.90)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory cache (populated at startup)
# ---------------------------------------------------------------------------

_cache: Dict = {}


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

VALID_TRAFFIC = {"Low", "Medium", "High"}
VALID_CLIMATE = {"Normal", "Raining"}
VALID_WAITING = {"Low", "High"}


class PredictRequest(BaseModel):
    traffic: str
    climate: str
    waiting: str

    @field_validator("traffic")
    @classmethod
    def validate_traffic(cls, v: str) -> str:
        if v not in VALID_TRAFFIC:
            raise ValueError(f"traffic must be one of {sorted(VALID_TRAFFIC)}")
        return v

    @field_validator("climate")
    @classmethod
    def validate_climate(cls, v: str) -> str:
        if v not in VALID_CLIMATE:
            raise ValueError(f"climate must be one of {sorted(VALID_CLIMATE)}")
        return v

    @field_validator("waiting")
    @classmethod
    def validate_waiting(cls, v: str) -> str:
        if v not in VALID_WAITING:
            raise ValueError(f"waiting must be one of {sorted(VALID_WAITING)}")
        return v


class PredictResponse(BaseModel):
    state: str
    recommended_mode: str
    v_star: float
    q_values: Dict[str, float]
    explanation: str


class PolicyEntry(BaseModel):
    state: str
    traffic: str
    climate: str
    waiting: str
    recommended_mode: str
    v_star: float


class StateInfo(BaseModel):
    index: int
    label: str
    traffic: str
    climate: str
    waiting: str
    description: str


class SimulateRequest(BaseModel):
    state: str
    steps: int = 10

    @field_validator("state")
    @classmethod
    def validate_state(cls, v: str) -> str:
        env_labels = {
            "LNL", "LNH", "LRL", "LRH", "MNL", "MNH",
            "MRL", "MRH", "HNL", "HNH", "HRL", "HRH",
        }
        if v not in env_labels:
            raise ValueError(f"state must be one of {sorted(env_labels)}")
        return v

    @field_validator("steps")
    @classmethod
    def validate_steps(cls, v: int) -> int:
        if v < 1 or v > 500:
            raise ValueError("steps must be between 1 and 500")
        return v


class SimulateResponse(BaseModel):
    trajectory: List[Dict]
    total_reward: float
    modes_used: Dict[str, int]


class HealthResponse(BaseModel):
    status: str
    model: str
    version: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_explanation(
    state_label: str, action_name: str, env: CommuteEnv, state_idx: int
) -> str:
    """Generate a human-readable explanation for the recommendation."""
    traffic, climate, waiting = env.STATES[state_idx]
    params = env.MODE_PARAMS[action_name]
    traffic_i = env.TRAFFIC_IDX[traffic]
    base_time = params["time"][traffic_i]
    rain_dt = params["rain_dt"] if climate == "Raining" else 0
    wait_time = 0
    if action_name in env.WAITING_MODES:
        wait_idx = 0 if waiting == "Low" else 1
        wait_time = params["wait"][wait_idx]
    ow_time = base_time + rain_dt + wait_time
    rt_time = 2 * ow_time
    rt_cost = 2 * (params["base_cost"] + (params["rain_dc"] if climate == "Raining" else 0))
    cond_str = f"{traffic.lower()} traffic"
    if climate == "Raining":
        cond_str += ", raining"
    return (
        f"Under {cond_str} with {waiting.lower()} waiting, "
        f"{action_name} minimises total cost "
        f"(₹{rt_cost} + {rt_time} min round-trip)."
    )


def _get_state_idx(env: CommuteEnv, traffic: str, climate: str, waiting: str) -> int:
    """Look up state index from (Traffic, Climate, Waiting) tuple."""
    target = (traffic, climate, waiting)
    for idx, state in enumerate(env.STATES):
        if state == target:
            return idx
    raise HTTPException(status_code=422, detail=f"State not found: {target}")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["Info"])
def root():
    """Root endpoint to prevent 404 when visiting localhost:8000."""
    return {"message": "Welcome to the Commute MDP Inference API. Visit /docs for documentation."}


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health() -> HealthResponse:
    """Service health check."""
    return HealthResponse(status="ok", model="ValueIteration", version="1.0.0")


@app.get("/states", response_model=List[StateInfo], tags=["Info"])
def get_states() -> List[StateInfo]:
    """List all 12 MDP states with descriptions."""
    env: CommuteEnv = _cache["env"]
    return [
        StateInfo(
            index=i,
            label=env.state_label(i),
            traffic=env.STATES[i][0],
            climate=env.STATES[i][1],
            waiting=env.STATES[i][2],
            description=env.state_description(i),
        )
        for i in range(12)
    ]


@app.get("/policy", response_model=List[PolicyEntry], tags=["Policy"])
def get_policy() -> List[PolicyEntry]:
    """Return the full optimal policy table (all 12 states)."""
    env: CommuteEnv = _cache["env"]
    policy = _cache["policy"]
    V_star = _cache["V_star"]

    return [
        PolicyEntry(
            state=env.state_label(s),
            traffic=env.STATES[s][0],
            climate=env.STATES[s][1],
            waiting=env.STATES[s][2],
            recommended_mode=env.ACTIONS[policy[s]],
            v_star=float(V_star[s]),
        )
        for s in range(12)
    ]


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(req: PredictRequest) -> PredictResponse:
    """
    Recommend the optimal commute mode for given traffic/climate/waiting conditions.
    """
    env: CommuteEnv = _cache["env"]
    policy = _cache["policy"]
    V_star = _cache["V_star"]
    Q = _cache["Q"]

    state_idx = _get_state_idx(env, req.traffic, req.climate, req.waiting)
    action_idx = int(policy[state_idx])
    action_name = env.ACTIONS[action_idx]
    label = env.state_label(state_idx)

    q_values = {env.ACTIONS[a]: float(Q[state_idx, a]) for a in range(6)}
    explanation = _build_explanation(label, action_name, env, state_idx)

    return PredictResponse(
        state=label,
        recommended_mode=action_name,
        v_star=float(V_star[state_idx]),
        q_values=q_values,
        explanation=explanation,
    )


@app.post("/simulate", response_model=SimulateResponse, tags=["Simulation"])
def simulate(req: SimulateRequest) -> SimulateResponse:
    """
    Simulate a trajectory of `steps` steps starting from the given state,
    following the optimal VI policy.
    """
    import numpy as np

    env: CommuteEnv = _cache["env"]
    policy = _cache["policy"]
    R = env.get_reward_matrix()
    P = env.TRANSITION_MATRIX

    rng = np.random.default_rng(42)
    state_idx = env.label_to_state(req.state)

    trajectory = []
    total_reward = 0.0
    discount = 1.0
    modes_used: Dict[str, int] = {}

    for step in range(req.steps):
        action_idx = int(policy[state_idx])
        action_name = env.ACTIONS[action_idx]
        reward = float(R[state_idx, action_idx])
        trajectory.append({
            "step": step + 1,
            "state": env.state_label(state_idx),
            "action": action_name,
            "reward": reward,
            "discounted_reward": discount * reward,
        })
        total_reward += discount * reward
        discount *= 0.90

        modes_used[action_name] = modes_used.get(action_name, 0) + 1
        probs = P[state_idx] / P[state_idx].sum()
        next_state = int(rng.choice(12, p=probs))
        state_idx = next_state

    return SimulateResponse(
        trajectory=trajectory,
        total_reward=total_reward,
        modes_used=modes_used,
    )
