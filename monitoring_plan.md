# Monitoring Plan — Commute MDP Production System

## Overview

This document defines the monitoring strategy for the deployed Value Iteration
commute recommendation system. The system makes daily mode recommendations for
an 8 km Home→College commute across 12 environment states. Monitoring ensures
the deployed policy remains valid as real-world conditions evolve.

---

## 1. Data Drift Detection

**Metric:** KL Divergence between observed and training state-visit distributions.

The empirical transition matrix was estimated from a 25-day dataset (seed=2024).
Over time, the distribution of observed states may shift — for example, if
commute patterns change seasonally or due to infrastructure changes.

**Additional monitoring dimensions:** transport-mode usage distribution and
rain-condition sensitivity over the same interval.

**Method:**
- Maintain a **rolling 30-day state visit frequency counter** `q[s]` from live
  prediction logs.
- Compare against the training prior distribution `p[s]` derived from the
  stationary distribution of the transition matrix.
- Compute:
  ```
  KL(q || p) = Σ_s q[s] * log(q[s] / p[s])
  ```
- **Alert threshold:** KL divergence > 0.10 triggers a "data drift" alert.
- **Action:** Flag for manual review and optionally trigger retraining if
  sustained for >5 consecutive days.

**Implementation:** Run nightly via a cron job that reads the prediction CSV log
and computes KL divergence using `scipy.special.kl_div`.

---

## 2. Model Performance Monitoring

**Metric:** 7-day rolling average of daily actualised reward.

The optimal policy's V*(LNL) = −2405.62 serves as the performance anchor
(best achievable state). Each day, the actual travel time and cost are logged
from user feedback or GPS telemetry.

**Actualised reward formula:**
```
R_actual = -(alpha * actual_cost + beta * actual_time)
```

**Alert criteria:**
- Compute 7-day rolling average of `R_actual`.
- If `rolling_avg < 0.90 * V*(LNL)` (i.e., < −2165.06), trigger a
  **reward degradation** alert.
- Secondary alert: if the fraction of days where the recommended mode is
  unavailable (e.g., Metro strike) exceeds 20%, trigger a **mode availability alert**.
- **Average commute time monitoring**: Track the 7-day rolling average of `actual_travel_time_min`. If it exceeds baseline by 15%, flag an alert.
- **Waiting penalty monitoring**: Monitor `actual_wait_time` relative to baseline expectations. Significant deviations indicate infrastructure changes.
- **Policy drift monitoring**: Monitor the fraction of Metro/Bike/Auto recommendations weekly to detect drift.
- **Rain-condition sensitivity**: Monitor if users deviate significantly from recommendations during rainy states.
- **Abnormal traffic spikes**: Check daily traffic states. If High Traffic states exceed 40% of observations over 3 days, trigger a traffic spike alert.

**Dashboard:** Track daily `R_actual` vs `V*(s)` for the observed state in
MLflow under the `production_monitoring` experiment.

---

## 3. Concept Drift Detection

**Trigger:** Significant change in the empirical transition matrix.

Real-world events that invalidate the transition model:
- New Metro line opening (changes waiting times)
- Road widening or new flyover (changes High→Low traffic transition probability)
- Seasonal monsoon pattern shift (changes Normal↔Raining frequency)

**Detection method:**
1. Accumulate a fresh 25-day transition count matrix `N_new[s, s']` from
   production logs (recorded state + next observed state).
2. Estimate `P_new[s, s'] = N_new[s, s'] / Σ_{s'} N_new[s, s']`.
3. Compute element-wise absolute difference: `||P_new - P_train||_max`.
4. **Threshold:** If `max|P_new - P_train| > 0.15` for any row, flag concept drift.

**Action:** Retrain VI on the updated transition matrix and redeploy.

---

## 4. Retraining Trigger Criteria

Retraining is triggered automatically when **any** of the following conditions hold:

| Condition | Threshold | Check Frequency |
|-----------|-----------|-----------------|
| KL divergence (state visits) | > 0.10 | Daily |
| 7-day rolling reward drop | > 10% below V*(LNL) | Daily |
| Transition matrix max deviation | > 0.15 | After every 25 new days |
| New transport mode availability | Any new mode added | On-demand |
| Model age | > 90 days without retraining | Monthly |

Retraining runs `python -m src.train --config configs/value_iteration.yaml`
with updated transition data, and promotes the new policy to production if
`policy_match_vs_paper` drops below 85% (indicating environmental change).

---

## 5. Logging Strategy

Every prediction is logged to two sinks:

### 5a. CSV Log (`logs/predictions.csv`)
Fields logged per request:
```
timestamp, state_label, traffic, climate, waiting,
recommended_mode, v_star, actual_mode_taken,
actual_travel_time_min, actual_cost_inr,
actualised_reward, user_satisfaction_1_5
```
- `actual_mode_taken`, `actual_travel_time_min`, `actual_cost_inr` are
  populated via a post-trip feedback endpoint (`POST /feedback`).
- Log rotation: daily files, retained for 90 days.

### 5b. MLflow Metrics (`production_monitoring` experiment)
- **Per prediction:** logged via MLflow as a run with step = Unix timestamp.
- **Daily summary run:** avg reward, KL divergence, recommendation counts by mode.
- Artifacts: daily state distribution plot, reward trend chart.

---

## 6. Alerting Mechanism

A lightweight Python script `scripts/monitor.py` runs nightly via `cron`:

```
0 23 * * * cd /app && python scripts/monitor.py >> logs/monitor.log 2>&1
```

**Alert channels:**
1. **Email:** via `smtplib` to the team distribution list when any threshold is breached.
2. **Slack webhook:** POST to `#mlops-alerts` channel with a structured JSON payload.
3. **MLflow tag:** Sets `alert=drift` or `alert=performance` on the daily monitoring run.

**Alert payload example:**
```json
{
  "level": "WARNING",
  "metric": "kl_divergence",
  "value": 0.13,
  "threshold": 0.10,
  "message": "State distribution KL divergence exceeds 0.10. Consider retraining.",
  "timestamp": "2025-01-15T23:00:00"
}
```

Alerts are suppressed if the same condition fires on 2+ consecutive days
(once-per-incident policy) until resolved or acknowledged.

---

## Summary Table

| Monitoring Dimension | Metric | Threshold | Action |
|---------------------|--------|-----------|--------|
| Data Drift | KL divergence | > 0.10 | Alert + review |
| Reward Degradation | 7-day rolling reward | < −2165.06 | Alert + retrain |
| Transition Probability Drift | Transition matrix deviation | > 0.15 | Retrain |
| Transport-mode Usage Distribution | Mode selection distribution | Deviates > 15% from baseline | Alert + analyze |
| Rain-condition Sensitivity | Rainy-state reward drift | > 10% | Alert + review |
| Policy Drift | Recommendation distribution shifts | > 15% change in 7 days | Alert + review |
| Average Commute Time | 7-day rolling actual time | > 15% increase | Alert + analyze |
| Waiting Penalty | 7-day rolling actual wait time | > 20% increase | Alert + review |
| Abnormal Traffic Spikes | High Traffic state frequency | > 40% over 3 days | Alert + adjust transition |
| Model Age | Days since last training | > 90 days | Scheduled retrain |
| Mode Availability | Unavailable recommendations | > 20% | Alert + fallback |
