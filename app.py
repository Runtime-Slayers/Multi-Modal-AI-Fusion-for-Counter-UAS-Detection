"""
Interactive Web Application Dashboard for Multi-Modal AI C-UAS Framework
Built with Streamlit and Plotly / Matplotlib.
"""
import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.data.simulator import generate_multimodal_scenario, CLASSES, TARGET_SPECS
from src.fusion.dempster_shafer import AdaptiveDempsterShaferFusion
from src.c2.threat_effector import ThreatEffectorEngine
from src.tracking.swarm_tracker import DroneSwarmTracker

st.set_page_config(
    page_title="C-UAS Multi-Modal AI Fusion Console",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark aesthetic
st.markdown("""
<style>
    .main { background-color: #0b0f19; }
    .stApp { color: #e2e8f0; }
    .css-1r650q0 { background-color: #111827; }
    .metric-card {
        background: rgba(17, 24, 39, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    }
    .badge-critical {
        background-color: #ef4444; color: white; padding: 4px 10px; border-radius: 6px; font-weight: bold;
    }
    .badge-high {
        background-color: #f97316; color: white; padding: 4px 10px; border-radius: 6px; font-weight: bold;
    }
    .badge-moderate {
        background-color: #eab308; color: black; padding: 4px 10px; border-radius: 6px; font-weight: bold;
    }
    .badge-low {
        background-color: #22c55e; color: white; padding: 4px 10px; border-radius: 6px; font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

st.title("⚡ Multi-Modal AI Fusion Counter-UAS Operations Console")
st.caption("Project P26 | Runtime-Slayers Research Group | Adaptive Dempster-Shafer (ADU-DS) Fusion Engine")

# Sidebar Controls
st.sidebar.header("🎛️ Simulation & Environment Controls")
target_class = st.sidebar.selectbox("Select Target Encounter Class", CLASSES, index=0)
distance_m = st.sidebar.slider("Target Distance (m)", 50, 2000, 350, 50)
wind_speed = st.sidebar.slider("Wind Speed (m/s)", 0.0, 15.0, 3.0, 0.5)
snr_db = st.sidebar.slider("Radar SNR (dB)", 0.0, 30.0, 15.0, 1.0)
lighting = st.sidebar.selectbox("Lighting & Atmosphere", ["noon", "dawn", "dusk", "night_ir", "haze", "rain"])
is_occluded = st.sidebar.checkbox("Visual Occlusion / Camouflage", value=False)
speed_ms = st.sidebar.slider("Approach Velocity (m/s)", 0.0, 45.0, 18.0, 1.0)

# Instantiate Engines
fusion_engine = AdaptiveDempsterShaferFusion()
threat_engine = ThreatEffectorEngine()
swarm_tracker = DroneSwarmTracker()

# Generate Scenario Data
scenario = generate_multimodal_scenario(
    target_class=target_class,
    distance_m=distance_m,
    wind_speed_ms=wind_speed,
    lighting=lighting,
    snr_db=snr_db,
    is_occluded=is_occluded,
    seed=42
)

target_idx = scenario["label"]

# Modality probabilities
p_R = np.full(len(CLASSES), 0.02)
p_R[target_idx] += 3.5
p_R /= p_R.sum()

p_A = np.full(len(CLASSES), 0.02)
if wind_speed < 6.0:
    p_A[target_idx] += 2.8
p_A /= p_A.sum()

p_V = scenario["visual_probs"]

# Fusion Context
context = {
    "distance_m": distance_m,
    "snr_db": snr_db,
    "wind_speed_ms": wind_speed,
    "visual_bbox_conf": scenario["visual_bbox_conf"],
    "is_occluded": is_occluded,
    "is_night": (lighting == "night_ir")
}

fusion_res = fusion_engine.fuse_multimodal(p_R, p_A, p_V, context_dict=context, use_adaptive=True)
pred_class_name = CLASSES[fusion_res["predicted_class_idx"]]

t_score, severity = threat_engine.calculate_threat_score(
    target_class=pred_class_name,
    confidence=fusion_res["confidence"],
    distance_m=distance_m,
    speed_ms=speed_ms
)
effector_res = threat_engine.recommend_effector(pred_class_name, distance_m, t_score)

# Top Metrics Row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Predicted Target Class", pred_class_name.upper())
with col2:
    st.metric("Fused Confidence", f"{fusion_res['confidence']*100:.1f}%")
with col3:
    st.metric("Threat Risk Score", f"{t_score*100:.1f}%")
with col4:
    st.metric("Primary Effector", effector_res["primary_effector"])

st.markdown("---")

# Main Content Layout: Sensor Displays & Fusion Analysis
left_col, right_col = st.columns([6, 5])

with left_col:
    st.subheader("📡 Sensor Modality Visualizations")
    tab1, tab2, tab3 = st.tabs(["Radar Micro-Doppler", "Acoustic Mel-Spectrogram", "Visual Embedding & Conf"])

    with tab1:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        im = ax.imshow(scenario["radar_spectrogram"], aspect="auto", cmap="viridis", origin="lower")
        ax.set_title("X-band Micro-Doppler Time-Frequency Spectrogram (128x128)")
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Doppler Freq Bin")
        plt.colorbar(im, ax=ax)
        st.pyplot(fig)
        plt.close()

    with tab2:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        im = ax.imshow(scenario["acoustic_spectrogram"], aspect="auto", cmap="magma", origin="lower")
        ax.set_title(f"Acoustic Mel-Spectrogram (Wind: {wind_speed} m/s)")
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Mel Freq Bin")
        plt.colorbar(im, ax=ax)
        st.pyplot(fig)
        plt.close()

    with tab3:
        st.write(f"**Visual Bounding Box Confidence:** `{scenario['visual_bbox_conf']*100:.1f}%`")
        st.write(f"**Lighting Mode:** `{lighting}` | **Occlusion:** `{is_occluded}`")
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.bar(CLASSES, p_V, color="#9467bd")
        plt.xticks(rotation=90, fontsize=8)
        ax.set_title("Visual EfficientNet Classifier Probability Output")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

with right_col:
    st.subheader("📊 Dynamic Dempster-Shafer Uncertainty Breakdown")
    u = fusion_res["uncertainties"]

    uncert_df = pd.DataFrame({
        "Sensor Modality": ["Radar (X-band)", "Acoustic Array", "Visual Camera"],
        "Dynamic Uncertainty (u_s)": [u["radar"], u["acoustic"], u["visual"]],
        "Reliability Weight (1 - u_s)": [1.0 - u["radar"], 1.0 - u["acoustic"], 1.0 - u["visual"]]
    })
    st.dataframe(uncert_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(["Radar", "Acoustic", "Visual"], [u["radar"], u["acoustic"], u["visual"]], color=["#1f77b4", "#d62728", "#9467bd"])
    ax.set_ylim([0, 1.0])
    ax.set_ylabel("Uncertainty Mass u_s")
    ax.set_title("ADU-DS Context-Aware Sensor Uncertainty")
    for i, v in enumerate([u["radar"], u["acoustic"], u["visual"]]):
        ax.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')
    st.pyplot(fig)
    plt.close()

    st.markdown("### 🎯 C2 Effector Engagement Recommendation")
    st.info(f"**Action Command:** `{effector_res['action_command']}`\n\n"
            f"**Expected Success Probability:** `{effector_res['success_probability']*100:.0f}%`\n\n"
            f"**Description:** {effector_res['details']['description']}")

st.markdown("---")
st.subheader("🐝 Drone Swarm Spectral Tracker Simulation")
if st.button("Simulate Range-Doppler Swarm Cluster Detection"):
    rd_map = np.random.exponential(scale=0.05, size=(128, 128))
    for r, d in [(30, 45), (32, 48), (75, 90), (78, 92), (105, 55)]:
        rd_map[r-2:r+3, d-2:d+3] += 5.0

    n_drones, clusters = swarm_tracker.cluster_swarm_doppler(rd_map)
    st.success(f"Successfully decomposed Range-Doppler map: Detected **{n_drones} discrete drone targets** in swarm cluster!")
    
    col_a, col_b = st.columns([6, 5])
    with col_a:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.imshow(rd_map, aspect="auto", cmap="jet", origin="lower", extent=[-50, 50, 0, 2000])
        ax.set_xlabel("Doppler Velocity (m/s)")
        ax.set_ylabel("Target Range (m)")
        ax.set_title("Range-Doppler Map with 5 Drone Swarm Spectral Flashes")
        st.pyplot(fig)
        plt.close()
    with col_b:
        cluster_df = pd.DataFrame(clusters)
        st.dataframe(cluster_df, use_container_width=True)
