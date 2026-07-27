"""
Visual Classifier and OOD/Adversarial Detector
Processes visual embedding features (128-dim) and image crops.
Calculates visual prediction vector p_V, detection confidence, and feature entropy.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class VisualDetectorClassifier(nn.Module):
    """
    Visual EfficientNet-proxy classifier for target detection and 12-class identification.
    Input: (Batch, 128) feature embeddings or visual crops.
    Output: logits, 12-class probability p_V, visual confidence score, visual entropy.
    """
    def __init__(self, in_features=128, num_classes=12, hidden_dim=256):
        super(VisualDetectorClassifier, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes)
        )
        self.conf_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, 128)
        feature = self.net[:6](x) # up to second ReLU
        logits = self.net[6:](feature)
        probs = F.softmax(logits, dim=-1)
        
        # Bounding box / target detection confidence
        bbox_conf = self.conf_head(feature).squeeze(-1)
        
        # Normalized visual entropy: H(p) = -sum(p * log(p)) / log(C)
        entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=-1) / torch.log(torch.tensor(probs.size(-1), dtype=torch.float32))
        return logits, probs, bbox_conf, entropy


if __name__ == "__main__":
    model = VisualDetectorClassifier()
    dummy_embed = torch.randn(4, 128)
    logits, probs, conf, entropy = model(dummy_embed)
    print("Visual Detector Model executed successfully.")
    print("  Logits shape:", logits.shape)
    print("  Probs shape:", probs.shape)
    print("  Conf shape:", conf.shape)
    print("  Entropy shape:", entropy.shape)
