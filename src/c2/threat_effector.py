"""
Command & Control (C2) AI Threat Risk Scoring & Effector Allocation Engine
Calculates target threat severity score (0-100%) and allocates optimal C-UAS effectors.
Addresses Section 6.3 Limitation 3 (System detects and classifies but does not neutralise drones).
"""
import numpy as np

# Threat severity weights by target class
THREAT_WEIGHTS = {
    "weaponized_quadcopter": 0.95,
    "hexacopter":            0.85,
    "fixed_wing_uas":        0.80,
    "micro_racing_drone":   0.65,
    "commercial_quadcopter": 0.50,
    "hobbyist_toy_drone":    0.20,
    "migrating_bird_flock":  0.05,
    "eagle_raptor":          0.02,
    "small_bird":            0.01,
    "ground_military_vehicle": 0.40,
    "civilian_car":          0.10,
    "ground_clutter":        0.00
}

EFFECTOR_CATALOG = {
    "DIRECTIONAL_RF_JAMMER": {
        "description": "Multi-band 2.4/5.8 GHz & GNSS Directional Jammer",
        "effective_range_m": 2000.0,
        "collateral_risk": "LOW",
        "best_against": ["commercial_quadcopter", "hobbyist_toy_drone", "micro_racing_drone", "weaponized_quadcopter"]
    },
    "HIGH_POWER_MICROWAVE": {
        "description": "HPM Pulse Emitter for Drone Swarm Neutralization",
        "effective_range_m": 1000.0,
        "collateral_risk": "MEDIUM",
        "best_against": ["weaponized_quadcopter", "hexacopter", "fixed_wing_uas"]
    },
    "COUNTER_UAS_LASER": {
        "description": "10 kW High-Energy Laser Effector (Hard-Kill)",
        "effective_range_m": 1500.0,
        "collateral_risk": "HIGH",
        "best_against": ["fixed_wing_uas", "hexacopter", "weaponized_quadcopter"]
    },
    "NET_INTERCEPTOR_DRONE": {
        "description": "Autonomous Net-Shooting Interceptor UAS",
        "effective_range_m": 500.0,
        "collateral_risk": "VERY_LOW",
        "best_against": ["commercial_quadcopter", "weaponized_quadcopter", "hobbyist_toy_drone"]
    },
    "GPS_GNSS_SPOOFING": {
        "description": "Targeted Waypoint & Coordinate Spoofing",
        "effective_range_m": 3000.0,
        "collateral_risk": "LOW",
        "best_against": ["fixed_wing_uas", "hexacopter"]
    },
    "NO_ACTION": {
        "description": "Target Non-Threat / Monitor Only",
        "effective_range_m": 9999.0,
        "collateral_risk": "NONE",
        "best_against": ["migrating_bird_flock", "eagle_raptor", "small_bird", "civilian_car", "ground_clutter"]
    }
}


class ThreatEffectorEngine:
    """Calculates threat scores and recommends optimal countermeasure effectors."""
    def __init__(self, protected_zone_radius_m=1000.0):
        self.protected_zone_radius_m = protected_zone_radius_m

    def calculate_threat_score(
        self,
        target_class="weaponized_quadcopter",
        confidence=0.90,
        distance_m=400.0,
        speed_ms=18.0,
        heading_towards_zone=True
    ):
        """
        Calculates normalized threat score T_score in range [0.0, 1.0] (0 to 100%).
        T_score = W_class * Conf * Distance_Factor * Speed_Factor * Heading_Factor
        """
        w_class = THREAT_WEIGHTS.get(target_class, 0.10)
        
        # Distance factor: exponential urgency as target nears protected zone
        dist_factor = np.exp(-max(0.0, distance_m - 100.0) / self.protected_zone_radius_m)
        
        # Speed factor: faster targets pose higher threat
        speed_factor = float(np.clip(1.0 + (speed_ms / 30.0), 1.0, 2.0))
        
        # Heading factor
        heading_factor = 1.3 if heading_towards_zone else 0.7

        raw_score = w_class * confidence * dist_factor * speed_factor * heading_factor
        threat_score = float(np.clip(raw_score, 0.0, 1.0))

        if threat_score > 0.75:
            severity = "CRITICAL THREAT"
        elif threat_score > 0.50:
            severity = "HIGH THREAT"
        elif threat_score > 0.25:
            severity = "MODERATE THREAT"
        else:
            severity = "LOW THREAT / NON-HAZARD"

        return threat_score, severity

    def recommend_effector(self, target_class, distance_m, threat_score):
        """Recommends primary and backup C-UAS effectors based on threat profile and distance."""
        if threat_score < 0.20 or "bird" in target_class or "clutter" in target_class:
            return {
                "primary_effector": "NO_ACTION",
                "details": EFFECTOR_CATALOG["NO_ACTION"],
                "success_probability": 1.0,
                "action_command": "MONITOR_TRACK"
            }

        # Filter valid effectors within range
        candidates = []
        for name, spec in EFFECTOR_CATALOG.items():
            if name == "NO_ACTION":
                continue
            if distance_m <= spec["effective_range_m"]:
                prob = 0.92 if target_class in spec["best_against"] else 0.65
                candidates.append((name, spec, prob))

        if not candidates:
            return {
                "primary_effector": "DIRECTIONAL_RF_JAMMER",
                "details": EFFECTOR_CATALOG["DIRECTIONAL_RF_JAMMER"],
                "success_probability": 0.50,
                "action_command": "LONG_RANGE_MAX_POWER_RF_JAMMING"
            }

        # Sort by success probability and lower collateral risk
        candidates.sort(key=lambda x: x[2], reverse=True)
        best_name, best_spec, best_prob = candidates[0]

        return {
            "primary_effector": best_name,
            "details": best_spec,
            "success_probability": float(best_prob),
            "action_command": f"ENGAGE_{best_name}_TARGET_{target_class.upper()}"
        }


if __name__ == "__main__":
    engine = ThreatEffectorEngine()
    t_score, severity = engine.calculate_threat_score("weaponized_quadcopter", confidence=0.95, distance_m=350.0, speed_ms=20.0)
    effector = engine.recommend_effector("weaponized_quadcopter", distance_m=350.0, threat_score=t_score)

    print("C2 Threat Risk & Effector Engine executed successfully.")
    print(f"  Target: weaponized_quadcopter at 350m")
    print(f"  Threat Score: {t_score * 100:.1f}% ({severity})")
    print(f"  Recommended Effector: {effector['primary_effector']} (Success Prob: {effector['success_probability']*100:.0f}%)")
    print(f"  Action Command: {effector['action_command']}")
