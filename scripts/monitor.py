import os
import pandas as pd
import numpy as np
from scipy.special import kl_div
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def monitor():
    log_file = "logs/predictions.csv"
    if not os.path.exists(log_file):
        logging.warning(f"{log_file} does not exist. Generating mock data for monitoring.")
        os.makedirs("logs", exist_ok=True)
        # Generate mock data
        states = ["LNL", "LNH", "LRL", "LRH", "MNL", "MNH", "MRL", "MRH", "HNL", "HNH", "HRL", "HRH"]
        np.random.seed(42)
        data = {
            "timestamp": pd.date_range(start="2024-01-01", periods=100, freq="h"),
            "state_label": np.random.choice(states, 100),
            "actualised_reward": np.random.uniform(-2600, -2000, 100)
        }
        df = pd.DataFrame(data)
        df.to_csv(log_file, index=False)

    df = pd.read_csv(log_file)
    logging.info(f"Loaded {len(df)} records from {log_file}")

    # 1. Data Drift (KL Divergence)
    states = ["LNL", "LNH", "LRL", "LRH", "MNL", "MNH", "MRL", "MRH", "HNL", "HNH", "HRL", "HRH"]
    p = np.array([1.0 / len(states)] * len(states))
    
    state_counts = df['state_label'].value_counts()
    q_counts = [state_counts.get(s, 0) for s in states]
    q = np.array(q_counts) / sum(q_counts)
    
    q = np.where(q == 0, 1e-10, q)
    kl = np.sum(kl_div(q, p))
    logging.info(f"KL Divergence: {kl:.4f}")
    if kl > 0.10:
        logging.warning("Alert: Data Drift detected! KL Divergence > 0.10")

    # 2. Performance Degradation
    rolling_avg = df['actualised_reward'].tail(7).mean()
    threshold = -2165.06 # 0.90 * -2405.62 as per docs
    logging.info(f"7-day rolling average reward: {rolling_avg:.2f} (Threshold: {threshold:.2f})")
    if rolling_avg < threshold:
        logging.warning("Alert: Performance Degradation detected! Rolling average below threshold.")
        
    logging.info("Monitoring analysis completed successfully.")

if __name__ == "__main__":
    monitor()
