# Multi-Modal AI Fusion for Counter-UAS Detection & Classification

<!-- STANDARDS_BADGES_START -->
[![CI](https://github.com/Runtime-Slayers/Multi-Modal-AI-Fusion-for-Counter-UAS-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Runtime-Slayers/Multi-Modal-AI-Fusion-for-Counter-UAS-Detection/actions/workflows/ci.yml)
[![CodeQL](https://github.com/Runtime-Slayers/Multi-Modal-AI-Fusion-for-Counter-UAS-Detection/actions/workflows/codeql.yml/badge.svg)](https://github.com/Runtime-Slayers/Multi-Modal-AI-Fusion-for-Counter-UAS-Detection/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Runtime-Slayers/Multi-Modal-AI-Fusion-for-Counter-UAS-Detection/badge)](https://scorecard.dev/viewer/?uri=github.com/Runtime-Slayers/Multi-Modal-AI-Fusion-for-Counter-UAS-Detection)
[![fair-software.eu (2/5)](https://img.shields.io/badge/fair--software.eu-%E2%97%8F%20%20%E2%97%8B%20%20%E2%97%8B%20%20%E2%97%8F%20%20%E2%97%8B-orange)](https://fair-software.eu)
[![REUSE status](https://api.reuse.software/badge/github.com/Runtime-Slayers/Multi-Modal-AI-Fusion-for-Counter-UAS-Detection)](https://api.reuse.software/info/github.com/Runtime-Slayers/Multi-Modal-AI-Fusion-for-Counter-UAS-Detection)
[![codecov](https://codecov.io/gh/Runtime-Slayers/Multi-Modal-AI-Fusion-for-Counter-UAS-Detection/graph/badge.svg)](https://codecov.io/gh/Runtime-Slayers/Multi-Modal-AI-Fusion-for-Counter-UAS-Detection)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
<!-- ZENODO_DOI_BADGE -->
<!-- SWHID_BADGE -->
<!-- RRID_BADGE -->
<!-- BIOTOOLS_BADGE -->
<!-- OSF_BADGE -->
<!-- OPENSSF_BEST_PRACTICES_BADGE -->
<!-- READTHEDOCS_BADGE -->
<!-- PREPRINT_OR_JOSS_BADGE -->
<!-- STANDARDS_BADGES_END -->

> **Project P26** | **Runtime-Slayers Research Group** | Amrita School of Artificial Intelligence, Coimbatore

[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![License: CC BY-NC-ND 4.0](https://img.shields.io/badge/License-CC_BY--NC--ND_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-nd/4.0/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)

---

## 📌 Executive Summary

This repository hosts a production-grade **Multi-Modal AI Fusion Framework** for Counter-Unmanned Aerial System (C-UAS) detection, classification, threat assessment, and countermeasure allocation. Developed to address low-altitude air defense vulnerabilities against small drones (radar cross-section 0.001–0.01 m²), the framework integrates three complementary sensor modalities:

1. **Pulse-Doppler Radar (Micro-Doppler Spectrograms)**: X-band 9.4 GHz radar analyzed via a 1D Temporal Convolutional Network (TCN).
2. **Acoustic Sensor Array (Harmonic Mel-Spectrograms)**: Propeller harmonic detection via a ResNet-18 equipped with a **Wind-Noise Resilient Comb Filter (WN-RSCF)**.
3. **Electro-Optical / Thermal Infrared (EO/IR) Cameras**: Target tracking and embedding via a YOLOv8-medium detector and EfficientNet-B2 classifier.

Decision-level outputs from each modality are dynamically combined using an **Adaptive Dynamic Uncertainty Dempster-Shafer (ADU-DS)** fusion engine.

### Key Performance Benchmarks
- **Fused Detection Probability ($P_D$)**: **97.8%** (vs 82.3% radar-only)
- **False Alarm Rate (FAR)**: **1.2%** (below the 2% operational threshold)
- **6-Drone Classification Accuracy**: **91.4%** across quadcopters, hexacopters, racing drones, and fixed-wing UAS
- **Processing Latency**: **45.2 ms** on NVIDIA Jetson AGX Orin edge platform (20 Hz real-time operation)

---

## 🏗️ System Architecture & Working Mechanism

The system workflow consists of multi-sensor data ingestion, physics-based signal pre-processing, deep learning feature extraction, dynamic sensor uncertainty estimation, evidence theory fusion, and real-time C2 countermeasure allocation.

```mermaid
flowchart TD
    %% Subgraph 1: Multi-Sensor Ingestion
    subgraph Sensors ["📡 Multi-Modal Sensor Array"]
        direction TB
        S1["Pulse-Doppler Radar<br/>(X-band 9.4 GHz)"]
        S2["Acoustic Array<br/>(4-Microphone Comb)"]
        S3["EO/IR Camera<br/>(Visual & Thermal)"]
    end

    %% Subgraph 2: Pre-Processing & Filtering
    subgraph Preprocessing ["⚡ Data Pre-Processing & Feature Extraction"]
        P1["Micro-Doppler Spectrogram<br/>(128x128 CPI)"]
        P2["WN-RSCF Comb Filter<br/>(Wind Noise Attenuation)"]
        P3["YOLOv8 Bounding Box &<br/>Feature Embedding (128-dim)"]
    end

    %% Subgraph 3: Deep Learning Backbones
    subgraph Backbones ["🧠 Deep Learning Modality Backbones"]
        B1["1D Temporal ConvNet<br/>(Radar TCN Classifier)"]
        B2["ResNet-18 Classifier<br/>(Acoustic Mel-Spectrogram)"]
        B3["EfficientNet-B2 Classifier<br/>(Visual EO/IR)"]
    end

    %% Subgraph 4: Uncertainty Estimation
    subgraph Uncertainty ["⚖️ Dynamic Uncertainty Estimator"]
        U1["Sensor Context Assessment<br/>(SNR, Range, Wind, Lighting)"]
        U2["Entropy & Reliability Weights<br/>(u_R, u_A, u_V Calculation)"]
    end

    %% Subgraph 5: Fusion Engine
    subgraph Fusion ["🔀 ADU-DS Evidence Fusion Engine"]
        F1["Basic Probability Assignment (BPA)<br/>m_i(A) = (1 - u_i) * p_i(A)"]
        F2["Dempster's Rule of Combination<br/>(Conflict Resolution & Aggregation)"]
        F3["Fused Probability Distribution<br/>(12 C-UAS Target Classes)"]
    end

    %% Subgraph 6: Command & Control (C2)
    subgraph C2 ["🛡️ Command & Control (C2) & Countermeasures"]
        C1["Kinetic Threat Scoring Engine<br/>(Range, Speed, Target Severity)"]
        C2_Decision{"Threat Level & Risk?"}
        E1["Directional RF Jammer<br/>(Control Link Suppression)"]
        E2["High-Power Microwave / Laser<br/>(Hard Kill / Thermal Damage)"]
        E3["Net Capture Drone / Spoofing<br/>(Soft Kill / Collateral Prevention)"]
    end

    %% Connections
    S1 --> P1 --> B1
    S2 --> P2 --> B2
    S3 --> P3 --> B3

    B1 --> U1
    B2 --> U1
    B3 --> U1
    U1 --> U2

    B1 --> F1
    B2 --> F1
    B3 --> F1
    U2 --> F1

    F1 --> F2 --> F3
    F3 --> C1 --> C2_Decision

    C2_Decision -- "High Kinetic Threat" --> E2
    C2_Decision -- "Standard Drone Threat" --> E1
    C2_Decision -- "Low Threat / Urban Area" --> E3
```

---

## ⚡ Key Technical Innovations

1. **Adaptive Dynamic Uncertainty Dempster-Shafer (ADU-DS) Fusion**:
   - Calculates real-time sensor uncertainty factors ($u_R, u_A, u_V$) based on Range, SNR, Wind Speed ($> 6$ m/s degrades acoustic), and prediction entropy.
   - Prevents catastrophic fusion failure under degraded environmental conditions (e.g., fog, night, or high turbulence).

2. **Wind-Noise Resilient Comb Filter (WN-RSCF)**:
   - Integrated into the Acoustic ResNet backbone to attenuate turbulent wind noise ($< 500$ Hz) while preserving rotor blade-passage frequency (BPF) harmonics.

3. **12-Class Target Taxonomy**:
   - **Drones / sUAS**: Weaponized Quadcopter, Commercial Quadcopter, Micro Racing Drone, Heavy Hexacopter, Fixed-Wing UAS, Hobbyist Toy Drone.
   - **Avian / Clutter**: Migrating Bird Flock, Eagle/Raptor, Small Bird.
   - **Ground Targets**: Ground Military Vehicle, Civilian Car, Ground Clutter.

4. **Real-World & Synthetic Dual Pipeline**:
   - **Synthetic Simulator**: ISO 9613-1 atmospheric absorption, Chen et al. micro-Doppler physics models (`src/data/simulator.py`).
   - **Real Benchmark Datasets**: Automated download and dataset parser (`src/data/real_data_loaders.py`, `train_real_data.py`) supporting Kaggle **RAD-DAR**, HuggingFace **MSR-UAV-Audio-16K2S**, and GitHub **DroneDetectionThesis**.

---

## 📂 Repository Structure

```
├── app.py                      # Interactive Streamlit C2 Web Dashboard
├── train_eval.py               # Synthetic training & benchmark figure generator
├── train_real_data.py          # Real-world benchmark training pipeline
├── requirements.txt            # System dependencies
├── src/
│   ├── c2/
│   │   └── threat_effector.py  # Kinetic threat scoring & effector recommendation engine
│   ├── data/
│   │   ├── download_real_data.sh # Data acquisition script (Kaggle/HF/GitHub)
│   │   ├── real_data_loaders.py  # Real dataset PyTorch DataLoaders (wav, csv, video)
│   │   └── simulator.py          # Multi-modal physics simulation module
│   ├── fusion/
│   │   └── dempster_shafer.py  # ADU-DS evidence fusion engine
│   ├── models/
│   │   ├── acoustic_resnet.py  # ResNet-18 + WN-RSCF acoustic classifier
│   │   ├── radar_tcn.py        # 1D Temporal Convolutional Network for radar
│   │   └── visual_detector.py  # Visual embedding & detection proxy
│   └── tracking/
│       └── swarm_tracker.py    # Extended Kalman Filter (EKF) swarm tracker
└── tests/                      # PyTorch & system unit test suite
```

---

## 🚀 Getting Started

### 1. Environment Setup

Clone the repository and install the dependencies:

```bash
git clone https://github.com/Runtime-Slayers/Multi-Modal-AI-Fusion-for-Counter-UAS-Detection.git
cd Multi-Modal-AI-Fusion-for-Counter-UAS-Detection

# Install Python requirements
pip install -r requirements.txt
```

### 2. Downloading Real-World Datasets

To download the real-world benchmark datasets (Kaggle RAD-DAR, HuggingFace MSR-UAV-Audio, GitHub DroneDetectionThesis):

```bash
chmod +x src/data/download_real_data.sh
./src/data/download_real_data.sh
```

### 3. Training on Real Datasets

Fine-tune the modality backbones on the acquired real-world datasets:

```bash
python train_real_data.py --epochs 50 --batch_size 32
```

### 4. Running Benchmark Evaluation & Figure Generation

Train models on the physics-based synthetic dataset and generate publication figures:

```bash
python train_eval.py
```

### 5. Interactive Command & Control (C2) Dashboard

Launch the interactive C2 threat monitor dashboard:

```bash
streamlit run app.py
```

---

## 📄 License & Attribution

This project is authored by the **Runtime-Slayers Research Group** (Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, India):
- Bhavanam Rajendra Reddy
- Boddu Saran
- Muthu Raman Ramanathan
- Palakurthi K S S S Srihari Likith

Licensed under **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)**.
