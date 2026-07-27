"""
Automated Test Suite for Multi-Modal AI C-UAS Framework
Tests simulator, deep learning backbones, ADU-DS fusion, swarm tracking, and C2 effector allocation.
"""
import os
import sys
import unittest
import torch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.simulator import (
    simulate_radar_micro_doppler,
    simulate_acoustic_spectrogram,
    simulate_visual_features,
    generate_multimodal_scenario,
    CLASSES
)
from src.models.radar_tcn import RadarTCNClassifier
from src.models.acoustic_resnet import AcousticResNetClassifier
from src.models.visual_detector import VisualDetectorClassifier
from src.fusion.dempster_shafer import AdaptiveDempsterShaferFusion
from src.tracking.swarm_tracker import DroneSwarmTracker
from src.c2.threat_effector import ThreatEffectorEngine


class TestCounterUASFramework(unittest.TestCase):

    def test_data_simulator(self):
        scenario = generate_multimodal_scenario("weaponized_quadcopter", distance_m=400.0, seed=42)
        self.assertEqual(scenario["target_class"], "weaponized_quadcopter")
        self.assertEqual(scenario["radar_spectrogram"].shape, (128, 128))
        self.assertEqual(scenario["acoustic_spectrogram"].shape, (128, 128))
        self.assertEqual(scenario["visual_embedding"].shape, (128,))
        self.assertEqual(len(scenario["visual_probs"]), len(CLASSES))
        self.assertTrue(0.0 <= scenario["visual_bbox_conf"] <= 1.0)

    def test_radar_tcn_model(self):
        model = RadarTCNClassifier(num_classes=len(CLASSES))
        dummy_radar = torch.randn(2, 128, 128)
        logits, probs = model(dummy_radar)
        self.assertEqual(logits.shape, (2, len(CLASSES)))
        self.assertEqual(probs.shape, (2, len(CLASSES)))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5))

    def test_acoustic_resnet_model(self):
        model = AcousticResNetClassifier(num_classes=len(CLASSES))
        dummy_acoustic = torch.randn(2, 1, 128, 128)
        logits, probs = model(dummy_acoustic)
        self.assertEqual(logits.shape, (2, len(CLASSES)))
        self.assertEqual(probs.shape, (2, len(CLASSES)))

    def test_visual_detector_model(self):
        model = VisualDetectorClassifier(num_classes=len(CLASSES))
        dummy_visual = torch.randn(2, 128)
        logits, probs, conf, entropy = model(dummy_visual)
        self.assertEqual(logits.shape, (2, len(CLASSES)))
        self.assertEqual(probs.shape, (2, len(CLASSES)))
        self.assertEqual(conf.shape, (2,))
        self.assertEqual(entropy.shape, (2,))

    def test_adaptive_dempster_shafer_fusion(self):
        fusion_engine = AdaptiveDempsterShaferFusion()
        p_R = np.full(len(CLASSES), 0.01)
        p_R[0] = 0.89
        p_R /= p_R.sum()

        p_A = np.full(len(CLASSES), 0.01)
        p_A[0] = 0.89
        p_A /= p_A.sum()

        p_V = np.full(len(CLASSES), 0.01)
        p_V[0] = 0.89
        p_V /= p_V.sum()

        context = {"distance_m": 350.0, "snr_db": 18.0, "wind_speed_ms": 2.0, "visual_bbox_conf": 0.95}

        res = fusion_engine.fuse_multimodal(p_R, p_A, p_V, context_dict=context, use_adaptive=True)
        self.assertEqual(res["predicted_class_idx"], 0)
        self.assertTrue(res["confidence"] > 0.80)
        self.assertIn("uncertainties", res)
        self.assertTrue(0.0 <= res["conflict_K"] <= 1.0)

    def test_swarm_tracker(self):
        tracker = DroneSwarmTracker()
        rd_map = np.random.exponential(scale=0.05, size=(128, 128))
        rd_map[30, 40] = 10.0
        rd_map[31, 41] = 10.0

        num_drones, clusters = tracker.cluster_swarm_doppler(rd_map)
        self.assertTrue(num_drones >= 1)
        self.assertEqual(len(clusters), num_drones)

    def test_c2_threat_effector_engine(self):
        c2 = ThreatEffectorEngine()
        t_score, severity = c2.calculate_threat_score("weaponized_quadcopter", confidence=0.95, distance_m=300.0, speed_ms=22.0)
        self.assertTrue(0.0 <= t_score <= 1.0)
        self.assertIn("THREAT", severity)

        eff = c2.recommend_effector("weaponized_quadcopter", distance_m=300.0, threat_score=t_score)
        self.assertIn("primary_effector", eff)
        self.assertTrue(eff["success_probability"] > 0.50)


if __name__ == "__main__":
    unittest.main()
