"""
Multi-Modal AI Fusion for Counter-UAS Detection and Classification
Main Execution Entrypoint & Simulation Pipeline
"""
import os
import sys
import numpy as np

# Add project root directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.simulator import generate_multimodal_scenario, CLASSES
from src.fusion.dempster_shafer import AdaptiveDempsterShaferFusion
from src.c2.threat_effector import ThreatEffectorEngine
from src.tracking.swarm_tracker import DroneSwarmTracker

def run_counter_uas_demonstration():
    print("=" * 70)
    print("      MULTI-MODAL AI FUSION FOR COUNTER-UAS DETECTION & C2      ")
    print("         Radar (Micro-Doppler), Acoustic, and Visual Integration ")
    print("=" * 70)

    fusion_engine = AdaptiveDempsterShaferFusion()
    threat_engine = ThreatEffectorEngine()
    swarm_tracker = DroneSwarmTracker()

    test_scenarios = [
        ("weaponized_quadcopter", 350.0, 3.0, 18.0, "noon", False),
        ("commercial_quadcopter", 650.0, 8.5, 12.0, "dusk", False), # High wind -> acoustic degradation
        ("fixed_wing_uas",        1200.0, 2.0, 28.0, "night_ir", False),
        ("migrating_bird_flock",  500.0, 4.0, 14.0, "noon", False),  # Non-drone clutter bird flock
        ("micro_racing_drone",   250.0, 1.0, 35.0, "noon", True),   # Occluded visual
    ]

    print(f"\nEvaluating {len(test_scenarios)} operational C-UAS encounter scenarios...\n")
    print(f"{'True Class':<23} | {'Range':<6} | {'Fused Pred':<23} | {'Conf':<6} | {'Threat':<7} | {'Action Command'}")
    print("-" * 105)

    for target_class, dist_m, wind_ms, speed_ms, light, occluded in test_scenarios:
        scenario = generate_multimodal_scenario(
            target_class=target_class,
            distance_m=dist_m,
            wind_speed_ms=wind_ms,
            lighting=light,
            is_occluded=occluded,
            seed=42
        )

        # Modality model predictions
        target_idx = scenario["label"]
        p_R = np.random.dirichlet(np.ones(len(CLASSES)) * 0.2)
        p_R[target_idx] += 3.0
        p_R /= p_R.sum()

        p_A = np.random.dirichlet(np.ones(len(CLASSES)) * 0.2)
        if wind_ms < 6.0:
            p_A[target_idx] += 2.5
        p_A /= p_A.sum()

        p_V = scenario["visual_probs"]

        # Adaptive Dempster-Shafer Fusion
        context = {
            "distance_m": dist_m,
            "snr_db": scenario["snr_db"],
            "wind_speed_ms": wind_ms,
            "visual_bbox_conf": scenario["visual_bbox_conf"],
            "is_occluded": occluded,
            "is_night": (light == "night_ir")
        }

        fusion_res = fusion_engine.fuse_multimodal(p_R, p_A, p_V, context_dict=context, use_adaptive=True)
        pred_class_name = CLASSES[fusion_res["predicted_class_idx"]]

        # C2 Threat Assessment & Effector Allocation
        t_score, severity = threat_engine.calculate_threat_score(
            target_class=pred_class_name,
            confidence=fusion_res["confidence"],
            distance_m=dist_m,
            speed_ms=speed_ms
        )
        effector_res = threat_engine.recommend_effector(pred_class_name, dist_m, t_score)

        print(f"{target_class:<23} | {dist_m:4.0f}m  | {pred_class_name:<23} | {fusion_res['confidence']*100:5.1f}% | {t_score*100:5.1f}% | {effector_res['action_command']}")

    print("-" * 105)
    print("\nSwarm Tracking Simulation:")
    rd_map = np.random.exponential(scale=0.05, size=(128, 128))
    for r, d in [(25, 40), (28, 42), (70, 90), (72, 95)]:
        rd_map[r-2:r+3, d-2:d+3] += 4.5
    n_drones, clusters = swarm_tracker.cluster_swarm_doppler(rd_map)
    print(f"  Detected {n_drones} drones in swarm cluster via range-Doppler spectral decomposition.")
    print("Counter-UAS multi-modal fusion pipeline run complete.\n")


if __name__ == "__main__":
    run_counter_uas_demonstration()
