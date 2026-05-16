import os
import streamlit as st
import requests
import json
import pandas as pd
from PIL import Image
from pathlib import Path

# API Endpoint (runs on port 8000 by default)
API_URL = os.getenv("COMMUTE_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Commute MDP MLOps Project", page_icon="🚴", layout="wide")

st.title("🚴 Urban Commute MDP Planner & Evaluation Dashboard")
st.markdown("""
This dashboard provides real-time commute predictions using our Value Iteration agent,
and showcases the comprehensive MLOps evaluation results, sensitivity analyses, and SDG impact.
""")

tab1, tab2, tab3, tab4 = st.tabs([
    "Commute Prediction", 
    "Evaluation & Comparison", 
    "Model Plots & Visualizations",
    "Sensitivity & Monitoring"
])

# -----------------------------------------------------------------------------
# TAB 1: Prediction
# -----------------------------------------------------------------------------
with tab1:
    st.header("Plan Your Commute")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        traffic = st.selectbox("Traffic Condition", ["Low", "Medium", "High"])
    with col2:
        climate = st.selectbox("Climate Condition", ["Normal", "Raining"])
    with col3:
        waiting = st.selectbox("Waiting Time", ["Low", "High"])
        
    if st.button("Get Optimal Mode", type="primary"):
        try:
            response = requests.post(
                f"{API_URL}/predict",
                json={"traffic": traffic, "climate": climate, "waiting": waiting}
            )
            if response.status_code == 200:
                data = response.json()
                
                st.success(f"### Recommended Mode: **{data['recommended_mode']}**")
                st.info(f"**Explanation:** {data['explanation']}")
                
                st.markdown(f"**State Label:** `{data['state']}` | **Expected V*(s):** `{data['v_star']:.2f}`")
                
                st.subheader("Q-Values for all modes (Higher is better)")
                q_vals = pd.Series(data['q_values']).sort_values(ascending=False)
                st.bar_chart(q_vals)
            else:
                st.error(f"API Error: {response.status_code} - {response.text}")
        except requests.exceptions.ConnectionError:
            st.error("Could not connect to the API. Is the FastAPI server running on port 8000?")

# -----------------------------------------------------------------------------
# TAB 2: Evaluation Results
# -----------------------------------------------------------------------------
with tab2:
    st.header("Evaluation Report: Baseline vs RL Comparison")
    
    comp_path = Path("results/comparison_table.csv")
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        st.dataframe(comp_df.style.format({
            "Avg Reward": "{:.2f}", 
            "Policy Match vs VI (%)": "{:.1f}%",
            "Avg Commute Time": "{:.2f}",
            "Avg Wait Penalty": "{:.2f}",
            "Avg Transport Cost": "{:.2f}",
        }), use_container_width=True)
    else:
        st.warning("Comparison table not found.")

    report_path = Path("results/evaluation_report.json")
    if report_path.exists():
        with open(report_path, "r") as f:
            report = json.load(f)
            
        st.markdown("---")
        st.markdown(report.get("sdg_analysis", ""))
    else:
        st.warning("Evaluation report not found. Run `python -m src.experiments` first.")

# -----------------------------------------------------------------------------
# TAB 3: Plots
# -----------------------------------------------------------------------------
with tab3:
    st.header("Training and Evaluation Plots")
    
    plots_dir = Path("results/plots")
    if plots_dir.exists():
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("VI Convergence")
            if (plots_dir / "convergence_vi.png").exists():
                st.image(Image.open(plots_dir / "convergence_vi.png"), use_container_width=True)
                
            st.subheader("Agent Policy Heatmap")
            if (plots_dir / "policy_comparison.png").exists():
                st.image(Image.open(plots_dir / "policy_comparison.png"), use_container_width=True)
                
            st.subheader("Mode Selection Frequency")
            if (plots_dir / "mode_selection_frequency.png").exists():
                st.image(Image.open(plots_dir / "mode_selection_frequency.png"), use_container_width=True)
                
        with col2:
            st.subheader("Reward Distribution")
            if (plots_dir / "reward_boxplot.png").exists():
                st.image(Image.open(plots_dir / "reward_boxplot.png"), use_container_width=True)
                
            st.subheader("VI Q-Values Heatmap")
            if (plots_dir / "q_values_heatmap.png").exists():
                st.image(Image.open(plots_dir / "q_values_heatmap.png"), use_container_width=True)
                
            st.subheader("Policy Distribution")
            if (plots_dir / "policy_distribution.png").exists():
                st.image(Image.open(plots_dir / "policy_distribution.png"), use_container_width=True)
    else:
        st.warning("Plots directory not found. Run `python -m src.experiments` first.")

# -----------------------------------------------------------------------------
# TAB 4: Sensitivity & Monitoring
# -----------------------------------------------------------------------------
with tab4:
    st.header("Sensitivity Analysis & Production Monitoring")
    
    plots_dir = Path("results/plots")
    if (plots_dir / "sensitivity_mode_shifts.png").exists():
        st.subheader("Sensitivity Analysis: Policy Shifts")
        st.image(Image.open(plots_dir / "sensitivity_mode_shifts.png"), use_container_width=True)
        st.markdown("""
        **Analysis:**
        - **High Traffic:** More states shift towards Metro due to increased traffic penalties on road transport (Auto/Car/Bus).
        - **High Rain:** Increased rain penalty shifts commuters towards covered modes, strongly favoring Metro over Bike.
        - **High Beta (Time Penalty):** Increases the cost of slow modes (Walk/Bus), forcing a shift to faster modes regardless of monetary cost.
        """)
        
    st.markdown("---")
    st.subheader("Production Monitoring Plan Summary")
    st.markdown("""
    The deployed system includes automated drift detection via `scripts/monitor.py`:
    - **KL Divergence (> 0.10):** Detects shift in state-visit distribution.
    - **Reward Degradation (< -2165):** Detects 7-day rolling average reward drops.
    - **Transition Probability Drift (> 0.15):** Detects infrastructure changes (e.g. new Metro line).
    - **Policy Drift:** Monitors frequency of Mode recommendations over time.
    """)
    st.success("MLOps tracking is active. Check `http://localhost:5001` to view MLflow experiments and metrics.")
