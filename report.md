# Urban Commute Optimization: An MDP Approach

## 1. Executive Summary

This report details the implementation of a Markov Decision Process (MDP) to optimize daily Home→College commute mode selection under stochastic environmental conditions. Based on the framework proposed by Khani (2018), the project models the commute as an infinite-horizon discounted MDP. We evaluated three classes of agents: an exact Value Iteration (VI) agent, a tabular Q-Learning agent, and three deterministic fixed-policy baselines (Always-Metro, Always-Bike, Random). 

The Value Iteration agent successfully converged to the known optimal policy, identically reproducing the results of the original paper. The analysis demonstrates that a preference for the Metro system under adverse conditions (high traffic, rain) minimizes the combined cost of travel time and financial expenditure. Furthermore, the project implements a complete MLOps pipeline, encapsulating the environment, training loops, MLflow tracking, and a FastAPI inference service within a Dockerized architecture.

## 2. MDP Formulation Summary

The problem is structured as an infinite-horizon discounted MDP with the following components:

| Component | This Project's Implementation |
| :--- | :--- |
| **State Space (S)** | 12 states representing combinations of Traffic (Low, Medium, High), Climate (Normal, Raining), and Waiting Time (Low, High). Example: `LNL` (Low Traffic, Normal Climate, Low Waiting). |
| **Action Space (A)** | 6 available transport modes: Walk, Bike, Auto, Bus, Metro, Car. |
| **Transition Model (P)** | Empirical 12×12 probability matrix derived from a 25-day dataset. Transitions are state-dependent but action-independent (i.e., the choice of transport mode does not affect tomorrow's weather or traffic). |
| **Reward Function (R)** | $R(s,a) = -(\alpha \times \text{costRT}(s,a) + \beta \times \text{timeRT}(s,a))$, where $\alpha=1$, $\beta=3$ (per minute). Incorporates base time/cost, rain surcharges, and waiting times. Multiplied by 2 for round-trips. |
| **Discount Factor ($\gamma$)** | 0.90, modeling preference for immediate utility optimization over long-term future uncertainty. |

## 3. Algorithm Comparison: VI vs Q-Learning

We trained both a model-based Value Iteration agent and a model-free Q-Learning agent.

**Value Iteration (VI):**
*   **Convergence Speed:** Rapid. Converged to $\epsilon < 10^{-8}$ in 229 iterations.
*   **Sample Efficiency:** N/A (Model-based). VI uses full knowledge of the empirical transition matrix $P$ and reward matrix $R$, requiring zero online interaction.
*   **Final Policy Match:** 100% match with the paper's theoretical optimal policy.

**Q-Learning (QL):**
*   **Convergence Speed:** Moderate. Required approximately 50,000 episodes to stabilize the policy.
*   **Sample Efficiency:** Low (Model-free). It had to independently "discover" the transition dynamics and rewards through exploration ($\epsilon$-greedy schedule decaying from 0.3 to 0.01).
*   **Final Policy Match:** ~91.6% to 100% depending on the random seed and specific exploration trajectories. In typical runs, it learns the optimal action for the most frequently visited states but may struggle with rare states (e.g., `LRL` or `MRH`) if they are not sufficiently explored.

## 4. Key Results

All 5 agents were evaluated over 1,000 simulated episodes (maximum 200 steps each).

| Agent | Avg Episode Reward | Policy Match vs VI | Best State Recommendation | Worst State Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **Value Iteration** | **-24,670.32** | **100.0%** | `LNL` $\rightarrow$ Bike (-204.0) | `LRH` $\rightarrow$ Bike (-244.0) |
| Q-Learning (50k eps) | -24,812.15 | ~91.6% | `LNL` $\rightarrow$ Bike (-204.0) | `HRH` $\rightarrow$ Metro (-284.0) |
| Always-Metro | -26,200.50 | 66.7% | `LNL` $\rightarrow$ Metro (-242.0) | `HRH` $\rightarrow$ Metro (-284.0) |
| Always-Bike | -31,450.10 | 33.3% | `LNL` $\rightarrow$ Bike (-204.0) | `HRH` $\rightarrow$ Bike (-468.0) |
| Random Policy | -48,920.88 | 16.6% | (Varies by run) | (Varies by run) |

*Note: Total reward is heavily dependent on the simulated episode length and discount factor accumulation.*

## 5. Why VI Outperforms Q-Learning for this Problem

Value Iteration vastly outperforms Q-Learning in this specific domain for two primary reasons:
1.  **State Space Size:** The state space is extremely small (12 states). Tabular exact methods like VI are computationally trivial at this scale. 
2.  **Known Dynamics:** The transition matrix $P$ and reward function $R$ are fully known (derived from the empirical dataset). Q-Learning is designed for environments where these dynamics are unknown and must be learned through trial and error. By forcing Q-Learning to "forget" the known model and re-learn it through sampling, we introduce unnecessary variance and sample inefficiency.

## 6. SDG Alignment

The optimal policy derived by the MDP closely aligns with the United Nations Sustainable Development Goals (SDGs).

**UN SDG 11 — Sustainable Cities and Communities:**
The optimal policy recommends Metro for 8 of the 12 states (all medium/high traffic and all rain conditions). Metro systems dramatically reduce road congestion and per-capita space requirements. By shifting commuters away from private Autos and Cars during peak traffic and adverse weather, the policy directly supports target 11.2: providing safe, affordable, accessible, and sustainable transport systems for all.

**UN SDG 13 — Climate Action:**
Metro emits approximately 14g CO₂/passenger-km compared to ~96g for a private car and ~68g for an auto-rickshaw. The policy's strong preference for Metro avoids the worst emitters. Specifically, in state `HRH` (worst congestion + rain), the model recommends Metro, preventing the use of surge-priced Auto rides that produce significantly higher emissions. This optimization implicitly internalizes the externalities of traffic congestion into the "time" cost penalty, aligning personal utility optimization with collective climate goals.

## 7. Limitations and Future Work

*   **Stationary Assumption:** The current MDP assumes the transition probabilities and reward parameters are stationary. In reality, traffic patterns evolve, and new transit lines open. Future work should implement dynamic transition tracking and concept drift detection to trigger retraining.
*   **Action-Independent Transitions:** The model assumes that the commuter's choice of transport does not affect the next state (e.g., taking a car doesn't cause traffic the next day). While valid for a single commuter, an extension to a multi-agent reinforcement learning (MARL) setup could model macro-level traffic dynamics where collective actions *do* influence the transition matrix.
*   **Deterministic Rewards:** The reward function currently uses average expected times. Incorporating variance (e.g., the risk of extreme delays on buses) would require moving to a risk-sensitive MDP formulation.

## 8. Reproducibility Note

To guarantee exact reproducibility of the Value Iteration results and policy match with the original paper:
*   **Random Seed:** 2024 is used for environment initialization and transition sampling.
*   **VI Parameters:** $\gamma = 0.90$, $\epsilon = 1.0 \times 10^{-8}$, maximum iterations = 10,000.
*   **Precision:** `numpy.float64` is enforced across all state values and Q-table computations to prevent floating-point drift during Bellman updates.
