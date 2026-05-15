import os
import streamlit as st
import requests
import json
import pandas as pd
from PIL import Image
from pathlib import Path

# API Endpoint (runs on port 8000 by default)
API_URL = os.getenv("COMMUTE_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Commute MDP Planner", page_icon="🚴", layout="wide")

st.title("🚴 Urban Commute MDP Planner")
st.markdown("Optimize your daily commute mode using Reinforcement Learning (Value Iteration).")

tab1, tab2, tab3 = st.tabs(["Commute Prediction", "Evaluation Results", "Model Performance Plots"])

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
    st.header("Evaluation Report")
    
    report_path = Path("results/evaluation_report.json")
    if report_path.exists():
        with open(report_path, "r") as f:
            report = json.load(f)
            
        st.subheader("Agent Comparison (1000 Simulated Episodes)")
        
        # Build comparison table
        agents_data = []
        for agent_name, metrics in report["agents"].items():
            agents_data.append({
                "Agent": agent_name.replace("_", " ").title(),
                "Avg Reward": metrics["avg_reward"],
                "Policy Match vs VI (%)": metrics["policy_match_vs_vi"],
                "Best State": metrics["best_state"],
                "Worst State": metrics["worst_state"],
            })
            
        df = pd.DataFrame(agents_data)
        st.dataframe(df.style.format({"Avg Reward": "{:.2f}", "Policy Match vs VI (%)": "{:.1f}%"}), use_container_width=True)
        
        st.markdown(report["sdg_analysis"])
    else:
        st.warning("Evaluation report not found. Run `python src/evaluate.py` first.")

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
                st.image(Image.open(plots_dir / "convergence_vi.png"), use_column_width=True)
                
            st.subheader("Agent Policy Heatmap")
            if (plots_dir / "policy_comparison.png").exists():
                st.image(Image.open(plots_dir / "policy_comparison.png"), use_column_width=True)
                
        with col2:
            st.subheader("Reward Distribution")
            if (plots_dir / "reward_boxplot.png").exists():
                st.image(Image.open(plots_dir / "reward_boxplot.png"), use_column_width=True)
                
            st.subheader("VI Q-Values Heatmap")
            if (plots_dir / "q_values_heatmap.png").exists():
                st.image(Image.open(plots_dir / "q_values_heatmap.png"), use_column_width=True)
    else:
        st.warning("Plots directory not found. Run `python src/evaluate.py` first.")
