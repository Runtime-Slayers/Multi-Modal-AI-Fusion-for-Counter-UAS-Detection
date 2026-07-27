"""
Adaptive Dynamic Uncertainty Dempster-Shafer (ADU-DS) Evidence Fusion Module
Combines Radar, Acoustic, and Visual modalities with context-aware uncertainty propagation.
Addresses Section 6.3 Limitation 1 (Fixed Sensor Uncertainty) and Limitation 3 (Adversarial/Occlusion Rejection).
"""
import numpy as np

class AdaptiveDempsterShaferFusion:
    """
    Adaptive Dynamic Uncertainty Dempster-Shafer (ADU-DS) Fusion Engine.
    Dynamically computes sensor uncertainties u_R, u_A, u_V based on environmental context,
    SNR, range, wind speed, bounding box confidence, and feature entropy.
    """
    def __init__(self, base_u_radar=0.15, base_u_acoustic=0.25, base_u_visual=0.10, conflict_threshold=0.65):
        self.base_u_radar = base_u_radar
        self.base_u_acoustic = base_u_acoustic
        self.base_u_visual = base_u_visual
        self.conflict_threshold = conflict_threshold

    def compute_dynamic_uncertainties(
        self,
        radar_entropy=0.1,
        acoustic_entropy=0.1,
        visual_entropy=0.1,
        distance_m=400.0,
        snr_db=15.0,
        wind_speed_ms=3.0,
        visual_bbox_conf=0.9,
        is_occluded=False,
        is_night=False
    ):
        """
        Dynamically calculates sensor uncertainty values u_R, u_A, u_V per sample.
        """
        # Radar uncertainty: degrades with distance, low SNR, and high spectrum entropy
        snr_penalty = max(0.0, (30.0 - snr_db) / 30.0) * 0.25
        dist_radar_penalty = (distance_m / 2500.0) * 0.15
        u_radar = self.base_u_radar + snr_penalty + dist_radar_penalty + (0.15 * radar_entropy)
        u_radar = float(np.clip(u_radar, 0.05, 0.95))

        # Acoustic uncertainty: heavily degrades with high wind (>6 m/s), distance (>1 km), and low SNR
        wind_penalty = (max(0.0, wind_speed_ms - 2.0) / 8.0) * 0.45
        dist_acoustic_penalty = (distance_m / 1200.0) * 0.35
        u_acoustic = self.base_u_acoustic + wind_penalty + dist_acoustic_penalty + (0.20 * acoustic_entropy)
        u_acoustic = float(np.clip(u_acoustic, 0.10, 0.95))

        # Visual uncertainty: degrades with low detection confidence, visual entropy, occlusion, and night
        conf_penalty = (1.0 - visual_bbox_conf) * 0.45
        occlusion_penalty = 0.50 if is_occluded else 0.0
        night_penalty = 0.35 if is_night else 0.0
        u_visual = self.base_u_visual + conf_penalty + occlusion_penalty + night_penalty + (0.25 * visual_entropy)
        u_visual = float(np.clip(u_visual, 0.05, 0.95))

        return {"radar": u_radar, "acoustic": u_acoustic, "visual": u_visual}

    def fuse_two_bpas(self, bpa1, bpa2, num_classes=12):
        """
        Fuses two Basic Probability Assignments (BPAs) using Dempster's rule of combination.
        bpa1, bpa2: dict containing singleton keys 'c_0'..'c_11' and frame key 'THETA'
        """
        fused = {}
        conflict_K = 0.0

        # Calculate conflict K = sum(m1(A) * m2(B)) for A intersection B = empty
        for i in range(num_classes):
            c_i = f"c_{i}"
            for j in range(num_classes):
                c_j = f"c_{j}"
                if i != j:
                    conflict_K += bpa1.get(c_i, 0.0) * bpa2.get(c_j, 0.0)

        normalization = max(1.0 - conflict_K, 1e-6)

        # Calculate combined focal elements
        for i in range(num_classes):
            c_i = f"c_{i}"
            # m1({ci})*m2({ci}) + m1({ci})*m2(THETA) + m1(THETA)*m2({ci})
            mass_ci = (
                bpa1.get(c_i, 0.0) * bpa2.get(c_i, 0.0) +
                bpa1.get(c_i, 0.0) * bpa2.get("THETA", 0.0) +
                bpa1.get("THETA", 0.0) * bpa2.get(c_i, 0.0)
            ) / normalization
            fused[c_i] = mass_ci

        # Frame of discernment THETA mass
        fused["THETA"] = (bpa1.get("THETA", 0.0) * bpa2.get("THETA", 0.0)) / normalization
        return fused, conflict_K

    def fuse_multimodal(
        self,
        p_radar,
        p_acoustic,
        p_visual,
        context_dict=None,
        use_adaptive=True
    ):
        """
        Fuses 3 probability vectors p_R, p_A, p_V using Dempster-Shafer theory.
        """
        num_classes = len(p_radar)

        # Calculate entropy for each probability vector
        ent_radar = float(-np.sum(p_radar * np.log(p_radar + 1e-9)) / np.log(num_classes))
        ent_acoustic = float(-np.sum(p_acoustic * np.log(p_acoustic + 1e-9)) / np.log(num_classes))
        ent_visual = float(-np.sum(p_visual * np.log(p_visual + 1e-9)) / np.log(num_classes))

        if use_adaptive and context_dict is not None:
            uncert = self.compute_dynamic_uncertainties(
                radar_entropy=ent_radar,
                acoustic_entropy=ent_acoustic,
                visual_entropy=ent_visual,
                distance_m=context_dict.get("distance_m", 400.0),
                snr_db=context_dict.get("snr_db", 15.0),
                wind_speed_ms=context_dict.get("wind_speed_ms", 3.0),
                visual_bbox_conf=context_dict.get("visual_bbox_conf", 0.9),
                is_occluded=context_dict.get("is_occluded", False),
                is_night=context_dict.get("is_night", False)
            )
        else:
            uncert = {"radar": self.base_u_radar, "acoustic": self.base_u_acoustic, "visual": self.base_u_visual}

        u_R, u_A, u_V = uncert["radar"], uncert["acoustic"], uncert["visual"]

        # Construct BPAs
        bpa_radar = {f"c_{i}": p_radar[i] * (1.0 - u_R) for i in range(num_classes)}
        bpa_radar["THETA"] = u_R

        bpa_acoustic = {f"c_{i}": p_acoustic[i] * (1.0 - u_A) for i in range(num_classes)}
        bpa_acoustic["THETA"] = u_A

        bpa_visual = {f"c_{i}": p_visual[i] * (1.0 - u_V) for i in range(num_classes)}
        bpa_visual["THETA"] = u_V

        # Combine Radar and Acoustic first
        bpa_RA, K1 = self.fuse_two_bpas(bpa_radar, bpa_acoustic, num_classes)
        # Combine (Radar + Acoustic) with Visual
        fused_bpa, K2 = self.fuse_two_bpas(bpa_RA, bpa_visual, num_classes)

        total_conflict = max(K1, K2)

        # Extract fused probabilities over singletons
        fused_probs = np.array([fused_bpa.get(f"c_{i}", 0.0) for i in range(num_classes)])
        fused_probs /= (fused_probs.sum() + 1e-9)

        pred_class_idx = int(np.argmax(fused_probs))
        confidence = float(fused_probs[pred_class_idx])

        has_conflict = total_conflict > self.conflict_threshold

        return {
            "fused_probs": fused_probs,
            "predicted_class_idx": pred_class_idx,
            "confidence": confidence,
            "uncertainties": uncert,
            "conflict_K": total_conflict,
            "has_high_conflict": has_conflict
        }


if __name__ == "__main__":
    fusion_engine = AdaptiveDempsterShaferFusion()
    
    # Test scenario: Visual sensor corrupted by adversarial patch / occlusion (conflicts with Radar)
    p_R = np.array([0.8, 0.1, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) # Radar says weaponized quadcopter
    p_A = np.array([0.7, 0.2, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) # Acoustic agrees
    p_V = np.array([0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.8, 0.1, 0.0, 0.0, 0.0, 0.0]) # Visual mistakenly says bird flock (adversarial/occluded)

    context = {"distance_m": 600.0, "snr_db": 12.0, "wind_speed_ms": 7.0, "visual_bbox_conf": 0.2, "is_occluded": True}

    res_adaptive = fusion_engine.fuse_multimodal(p_R, p_A, p_V, context_dict=context, use_adaptive=True)
    res_static = fusion_engine.fuse_multimodal(p_R, p_A, p_V, context_dict=context, use_adaptive=False)

    print("Adaptive DS Fusion Result (with dynamic uncertainty):")
    print("  Pred class idx:", res_adaptive["predicted_class_idx"], "Confidence:", round(res_adaptive["confidence"], 4))
    print("  Uncertainties:", res_adaptive["uncertainties"])
    print("  Conflict K:", round(res_adaptive["conflict_K"], 4))
    print("Static DS Fusion Result (fixed uncertainty):")
    print("  Pred class idx:", res_static["predicted_class_idx"], "Confidence:", round(res_static["confidence"], 4))
