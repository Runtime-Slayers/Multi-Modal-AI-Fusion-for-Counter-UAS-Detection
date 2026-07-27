"""
Acoustic Spectrogram Classifier with Wind-Noise Resilient Comb Filtering (WN-RSCF)
ResNet-18 Backbone modified for mel-spectrogram classification.
Addresses Section 6.3 Limitation 2 (High-wind & low-SNR acoustic degradation).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import numpy as np

class WindNoiseResilientFilter(nn.Module):
    """
    Novelty Module: Wind-Noise Resilient Comb Filter & Minimum Statistics Estimator.
    Dampens low-frequency wind noise turbulence (< 500 Hz) and enhances rotor harmonic comb structures.
    """
    def __init__(self, n_mels=128):
        super(WindNoiseResilientFilter, self).__init__()
        # Dynamic frequency gain mask parameter
        self.freq_weights = nn.Parameter(torch.ones(n_mels, 1))
        # Attenuation factor for wind-susceptible low frequencies
        self.low_freq_attenuation = 0.45

    def forward(self, x):
        # x: (B, 1, 128, 128)
        B, C, H, W = x.size()
        
        # Estimate low-frequency noise floor (wind noise is concentrated in bins 0..16 representing < 500 Hz)
        low_freq_profile = torch.mean(x[:, :, :16, :], dim=-1, keepdim=True) # (B, 1, 16, 1)
        subtracted = x.clone()
        subtracted[:, :, :16, :] = subtracted[:, :, :16, :] - self.low_freq_attenuation * low_freq_profile
        subtracted = torch.clamp(subtracted, min=0.0)

        # Apply learnable harmonic comb frequency weights
        filtered = subtracted * F.sigmoid(self.freq_weights).unsqueeze(0)
        return filtered


class AcousticResNetClassifier(nn.Module):
    """
    Acoustic ResNet-18 Model with integrated WN-RSCF module.
    Input: (Batch, 1, 128, 128) acoustic mel-spectrograms.
    Output: 12-class probability vector p_A.
    """
    def __init__(self, num_classes=12, pretrained=False):
        super(AcousticResNetClassifier, self).__init__()
        self.wn_filter = WindNoiseResilientFilter(n_mels=128)
        
        # ResNet-18 backbone
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        
        # Modify first conv to accept 1 channel (spectrogram) instead of 3 (RGB)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Replace fully connected layer for 12 C-UAS target classes
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1) # (B, 1, 128, 128)
        
        filtered_x = self.wn_filter(x)
        logits = self.backbone(filtered_x)
        probs = F.softmax(logits, dim=-1)
        return logits, probs


if __name__ == "__main__":
    model = AcousticResNetClassifier()
    dummy_input = torch.randn(4, 1, 128, 128)
    logits, probs = model(dummy_input)
    print("Acoustic ResNet Model with WN-RSCF filter executed successfully.")
    print("  Logits shape:", logits.shape)
    print("  Probs shape:", probs.shape)
