"""
Multi-Modal AI Fusion for Counter-UAS Detection and Classification
Radar, Acoustic, and Visual Sensor Integration
"""
import numpy as np

def simulate_radar_signature(drone_type="quadcopter", snr_db=10, n_samples=256, seed=42):
    np.random.seed(seed)
    noise = np.random.randn(n_samples)
    if drone_type == "quadcopter":
        # Micro-Doppler from 4 rotating blades
        t = np.linspace(0, 1, n_samples)
        sig = 0.5 * np.sin(2*np.pi*80*t) + 0.3 * np.sin(2*np.pi*160*t)
    elif drone_type == "fixed_wing":
        t = np.linspace(0, 1, n_samples)
        sig = 0.4 * np.sin(2*np.pi*30*t)
    else:
        sig = np.random.randn(n_samples) * 0.1
    snr  = 10 ** (snr_db / 10)
    sig += noise / np.sqrt(snr)
    return sig

def extract_micro_doppler_features(radar_sig, fs=1000):
    spectrum = np.abs(np.fft.rfft(radar_sig))
    freqs = np.fft.rfffreq(len(radar_sig), 1/fs) if False else np.linspace(0, fs/2, len(spectrum))
    # Peak frequency, bandwidth, spectral entropy
    peak_freq = freqs[np.argmax(spectrum)]
    bandwidth = np.sum(spectrum > spectrum.max()*0.5) * (fs/2/len(spectrum))
    spec_norm = spectrum / (spectrum.sum() + 1e-9)
    entropy   = -np.sum(spec_norm * np.log(spec_norm + 1e-9))
    return np.array([peak_freq, bandwidth, entropy, spectrum.max()])

def simulate_acoustic_signature(drone_type="quadcopter", n_samples=1024, seed=1):
    np.random.seed(seed)
    t = np.linspace(0, 1, n_samples)
    if drone_type == "quadcopter":
        sig = (np.sin(2*np.pi*100*t) + 0.5*np.sin(2*np.pi*200*t) +
               0.2*np.sin(2*np.pi*400*t))
    elif drone_type == "fixed_wing":
        sig = np.sin(2*np.pi*60*t) + 0.3*np.sin(2*np.pi*120*t)
    else:
        sig = np.random.randn(n_samples) * 0.3
    return sig + 0.1 * np.random.randn(n_samples)

def extract_acoustic_features(sig, fs=8000):
    spectrum = np.abs(np.fft.rfft(sig))
    mfcc_proxy = np.array([spectrum[max(0,i*10):(i+1)*10].mean() for i in range(13)])
    zcr = np.sum(np.diff(np.sign(sig)) != 0) / len(sig)
    rms = np.sqrt(np.mean(sig**2))
    return np.concatenate([mfcc_proxy, [zcr, rms]])

def dempster_shafer_fusion(radar_probs, acoustic_probs, classes=3):
    """D-S evidence fusion for multi-modal classification."""
    epsilon = 1e-6
    m1 = radar_probs / radar_probs.sum()
    m2 = acoustic_probs / acoustic_probs.sum()
    K  = 1 - np.sum([m1[i] * m2[j] for i in range(classes) for j in range(classes) if i != j])
    K  = max(K, epsilon)
    combined = np.array([m1[i] * m2[i] / K for i in range(classes)])
    combined /= combined.sum()
    return combined

def classify_drone(radar_feats, acoustic_feats):
    """Simple feature-based classifier."""
    radar_class    = np.array([0.7, 0.2, 0.1]) if radar_feats[0] > 50 else np.array([0.1, 0.6, 0.3])
    acoustic_class = np.array([0.65, 0.25, 0.1]) if acoustic_feats[-1] > 0.3 else np.array([0.2, 0.5, 0.3])
    fused = dempster_shafer_fusion(radar_class, acoustic_class)
    label_map = {0: "quadcopter", 1: "fixed_wing", 2: "unknown"}
    return label_map[np.argmax(fused)], fused

if __name__ == "__main__":
    drone_types = ["quadcopter", "fixed_wing", "unknown"]
    print("Counter-UAS multi-modal fusion detection:")
    for dt in drone_types:
        radar_sig = simulate_radar_signature(dt)
        acoustic_sig = simulate_acoustic_signature(dt)
        r_feats = extract_micro_doppler_features(radar_sig)
        a_feats = extract_acoustic_features(acoustic_sig)
        pred, probs = classify_drone(r_feats, a_feats)
        print(f"  True: {dt:12s}  Pred: {pred:12s}  Conf: {probs.max():.3f}")
    print("Counter-UAS fusion classification complete.")
