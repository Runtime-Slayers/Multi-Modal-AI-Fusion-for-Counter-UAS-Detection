"""
Multi-Modal Sensor Simulation Module for Counter-UAS
Simulates Radar micro-Doppler, Acoustic mel-spectrograms, and Visual imagery
across 12 target classes based on physical propagation models (ISO 9613-1, Chen et al. radar equations).
"""
import numpy as np
from scipy import signal

CLASSES = [
    "weaponized_quadcopter",
    "commercial_quadcopter",
    "micro_racing_drone",
    "hexacopter",
    "fixed_wing_uas",
    "hobbyist_toy_drone",
    "migrating_bird_flock",
    "eagle_raptor",
    "small_bird",
    "ground_military_vehicle",
    "civilian_car",
    "ground_clutter"
]

CLASS_MAP = {c: i for i, c in enumerate(CLASSES)}

# Physical parameters per target class
TARGET_SPECS = {
    "weaponized_quadcopter": {"blades": 4, "rpm": 5400, "blade_len": 0.25, "rcs": 0.015, "acoustic_power": 85, "speed": 18.0},
    "commercial_quadcopter": {"blades": 4, "rpm": 6000, "blade_len": 0.18, "rcs": 0.008, "acoustic_power": 78, "speed": 12.0},
    "micro_racing_drone":   {"blades": 3, "rpm": 12000, "blade_len": 0.08, "rcs": 0.002, "acoustic_power": 82, "speed": 35.0},
    "hexacopter":            {"blades": 6, "rpm": 4800, "blade_len": 0.30, "rcs": 0.030, "acoustic_power": 90, "speed": 15.0},
    "fixed_wing_uas":        {"blades": 1, "rpm": 7200, "blade_len": 0.15, "rcs": 0.050, "acoustic_power": 80, "speed": 25.0},
    "hobbyist_toy_drone":    {"blades": 4, "rpm": 4000, "blade_len": 0.06, "rcs": 0.001, "acoustic_power": 65, "speed": 5.0},
    "migrating_bird_flock":  {"blades": 0, "rpm": 180,  "blade_len": 0.40, "rcs": 0.040, "acoustic_power": 60, "speed": 14.0},
    "eagle_raptor":          {"blades": 0, "rpm": 120,  "blade_len": 0.90, "rcs": 0.010, "acoustic_power": 50, "speed": 20.0},
    "small_bird":            {"blades": 0, "rpm": 360,  "blade_len": 0.15, "rcs": 0.001, "acoustic_power": 45, "speed": 8.0},
    "ground_military_vehicle":{"blades": 0, "rpm": 0,    "blade_len": 0.00, "rcs": 2.500, "acoustic_power": 95, "speed": 10.0},
    "civilian_car":          {"blades": 0, "rpm": 0,    "blade_len": 0.00, "rcs": 1.200, "acoustic_power": 85, "speed": 15.0},
    "ground_clutter":        {"blades": 0, "rpm": 0,    "blade_len": 0.00, "rcs": 0.005, "acoustic_power": 40, "speed": 0.0},
}


def simulate_radar_micro_doppler(
    target_class="weaponized_quadcopter",
    distance_m=500.0,
    snr_db=15.0,
    n_time_steps=128,
    n_freq_bins=128,
    fc=9.4e9, # X-band 9.4 GHz
    seed=None
):
    """
    Simulates radar micro-Doppler time-frequency spectrogram (128x128) based on blade-tip modulation equation:
    f_micro = 2 * N_b * Omega * L_b / lambda_c
    """
    if seed is not None:
        np.random.seed(seed)

    spec = TARGET_SPECS.get(target_class, TARGET_SPECS["ground_clutter"])
    c = 3e8
    wavelength = c / fc
    
    t = np.linspace(0, 0.5, n_time_steps) # 0.5 sec CPI
    f = np.linspace(-500, 500, n_freq_bins)
    T, F = np.meshgrid(t, f)
    
    spectrogram = np.zeros((n_freq_bins, n_time_steps), dtype=np.float32)
    
    # Bulk Doppler shift
    bulk_doppler = (2 * spec["speed"] / wavelength)
    
    if spec["blades"] > 0:
        # Drone rotor micro-Doppler harmonics
        N_b = spec["blades"]
        Omega = (spec["rpm"] / 60.0) * 2 * np.pi
        v_tip = Omega * spec["blade_len"]
        f_max = (2 * v_tip / wavelength)
        
        # Blade flashing dynamics
        flash_freq = N_b * (spec["rpm"] / 60.0)
        micro_pattern = f_max * np.sin(2 * np.pi * flash_freq * T) + bulk_doppler
        
        # Superimpose micro-Doppler spectral energy
        for b in range(1, N_b + 1):
            harm_center = (b / N_b) * micro_pattern
            spectrogram += np.exp(-((F - harm_center)**2) / (2 * (25.0**2)))
    else:
        # Bird wing-flapping or ground vehicles
        if "bird" in target_class:
            flap_freq = spec["rpm"] / 60.0
            wing_doppler = bulk_doppler + 40.0 * np.sin(2 * np.pi * flap_freq * T)
            spectrogram += np.exp(-((F - wing_doppler)**2) / (2 * (40.0**2)))
        elif "vehicle" in target_class or "car" in target_class:
            spectrogram += np.exp(-((F - bulk_doppler)**2) / (2 * (15.0**2)))
        else: # Clutter
            spectrogram += np.exp(-(F**2) / (2 * (60.0**2)))

    # RCS distance attenuation (1/R^4 for monostatic radar)
    r_factor = (500.0 / max(distance_m, 10.0)) ** 2
    signal_power = spec["rcs"] * r_factor
    spectrogram *= signal_power

    # Additive Gaussian thermal noise & clutter
    snr_linear = 10 ** (snr_db / 10.0)
    noise_floor = spectrogram.max() / max(snr_linear, 1e-3)
    noise = np.random.exponential(scale=max(noise_floor, 1e-4), size=spectrogram.shape)
    
    spectrogram = np.log10(np.abs(spectrogram + noise) + 1e-6)
    spectrogram = (spectrogram - spectrogram.min()) / (spectrogram.max() - spectrogram.min() + 1e-8)
    return spectrogram.astype(np.float32)


def simulate_acoustic_spectrogram(
    target_class="weaponized_quadcopter",
    distance_m=500.0,
    wind_speed_ms=2.0,
    n_mels=128,
    n_time_steps=128,
    seed=None
):
    """
    Simulates acoustic mel-spectrogram (128x128) based on blade-passage frequency (BPF) harmonics
    and ISO 9613-1 atmospheric absorption + wind noise masking.
    S_drone(f) = sum_k A_k * delta(f - k * N_b * Omega / 60) + broadband
    """
    if seed is not None:
        np.random.seed(seed)

    spec = TARGET_SPECS.get(target_class, TARGET_SPECS["ground_clutter"])
    t = np.linspace(0, 1.0, n_time_steps)
    freqs = np.linspace(50, 8000, n_mels)
    F, T = np.meshgrid(freqs, t, indexing='ij')

    spectrogram = np.zeros((n_mels, n_time_steps), dtype=np.float32)
    
    if spec["blades"] > 0:
        bpf = spec["blades"] * (spec["rpm"] / 60.0) # Blade Passage Frequency
        # Harmonics (k = 1..8)
        for k in range(1, 9):
            harm_freq = k * bpf
            if harm_freq < 8000:
                amplitude = (1.0 / (k ** 0.8))
                spectrogram += amplitude * np.exp(-((F - harm_freq)**2) / (2 * (35.0**2)))
    elif "vehicle" in target_class or "car" in target_class:
        # Engine low-frequency hum
        spectrogram += np.exp(-((F - 180.0)**2) / (2 * (80.0**2))) + 0.5 * np.exp(-((F - 360.0)**2) / (2 * (100.0**2)))
    elif "bird" in target_class:
        # Chirp calls
        chirp = 2500.0 + 800.0 * np.sin(2 * np.pi * 3.0 * T)
        spectrogram += 0.6 * np.exp(-((F - chirp)**2) / (2 * (120.0**2)))

    # Atmospheric absorption (ISO 9613-1) & 1/r^2 spherical spreading
    dist_attenuation = 20 * np.log10(max(distance_m, 1.0))
    absorp_coeff = 0.005 * (freqs / 1000.0) ** 1.5 # dB per meter
    atmo_loss = np.outer(absorp_coeff, np.ones(n_time_steps)) * distance_m / 100.0

    received_db = spec["acoustic_power"] - dist_attenuation - atmo_loss
    linear_power = 10 ** (np.clip(received_db, -40, 100) / 20.0)
    spectrogram *= linear_power

    # Wind noise simulation (pink noise, higher energy at low frequencies < 500 Hz)
    wind_power = 0.05 * (wind_speed_ms ** 2.2)
    wind_profile = np.exp(-freqs / 400.0)[:, None] * wind_power
    wind_noise = np.random.rayleigh(scale=1.0, size=spectrogram.shape) * wind_profile
    
    ambient_noise = np.random.exponential(scale=0.01, size=spectrogram.shape)
    
    total_spectrogram = spectrogram + wind_noise + ambient_noise
    total_spectrogram = np.log10(np.abs(total_spectrogram) + 1e-6)
    total_spectrogram = (total_spectrogram - total_spectrogram.min()) / (total_spectrogram.max() - total_spectrogram.min() + 1e-8)
    return total_spectrogram.astype(np.float32)


def simulate_visual_features(
    target_class="weaponized_quadcopter",
    distance_m=500.0,
    lighting="noon",
    is_occluded=False,
    seed=None
):
    """
    Simulates visual feature embedding (128-dim vector) and target bounding box confidence.
    Incorporates distance resolution drop, lighting degradation, and occlusion.
    """
    if seed is not None:
        np.random.seed(seed)

    c_idx = CLASS_MAP[target_class]
    base_feat = np.zeros(len(CLASSES), dtype=np.float32)
    base_feat[c_idx] = 1.0

    # Expand to 128 dimensions via fixed projection + noise
    projection = np.random.RandomState(c_idx + 100).randn(len(CLASSES), 128)
    embedding = np.dot(base_feat, projection)

    # Lighting factor
    light_mult = {"noon": 1.0, "dawn": 0.8, "dusk": 0.6, "night_ir": 0.7, "haze": 0.5, "rain": 0.4}.get(lighting, 0.9)

    # Distance resolution attenuation
    dist_mult = max(0.1, 1.0 - (distance_m / 1500.0))

    if is_occluded:
        dist_mult *= 0.2

    feat_noise = np.random.randn(128) * (1.5 - (light_mult * dist_mult))
    embedding = embedding + feat_noise
    
    # Softmax visual confidence proxy
    logits = np.dot(embedding, projection.T)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()

    bbox_confidence = float(np.clip(probs[c_idx] * light_mult * dist_mult, 0.05, 0.99))
    return embedding.astype(np.float32), probs.astype(np.float32), bbox_confidence


def generate_multimodal_scenario(
    target_class="weaponized_quadcopter",
    distance_m=400.0,
    wind_speed_ms=3.0,
    lighting="noon",
    snr_db=15.0,
    is_occluded=False,
    seed=None
):
    """Generates synchronized radar, acoustic, and visual data for a single encounter scenario."""
    radar_spec = simulate_radar_micro_doppler(target_class, distance_m, snr_db, seed=seed)
    acoustic_spec = simulate_acoustic_spectrogram(target_class, distance_m, wind_speed_ms, seed=seed)
    vis_embed, vis_probs, bbox_conf = simulate_visual_features(target_class, distance_m, lighting, is_occluded, seed=seed)
    
    target_idx = CLASS_MAP[target_class]
    return {
        "target_class": target_class,
        "label": target_idx,
        "distance_m": distance_m,
        "wind_speed_ms": wind_speed_ms,
        "lighting": lighting,
        "snr_db": snr_db,
        "is_occluded": is_occluded,
        "radar_spectrogram": radar_spec,      # (128, 128)
        "acoustic_spectrogram": acoustic_spec, # (128, 128)
        "visual_embedding": vis_embed,         # (128,)
        "visual_probs": vis_probs,             # (12,)
        "visual_bbox_conf": bbox_conf
    }


if __name__ == "__main__":
    sample = generate_multimodal_scenario("weaponized_quadcopter", distance_m=350.0, seed=42)
    print("Multi-modal scenario generated successfully:")
    print("  Target:", sample["target_class"], "(Label:", sample["label"], ")")
    print("  Radar spec shape:", sample["radar_spectrogram"].shape)
    print("  Acoustic spec shape:", sample["acoustic_spectrogram"].shape)
    print("  Visual bbox conf:", round(sample["visual_bbox_conf"], 4))
