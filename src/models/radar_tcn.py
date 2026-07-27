"""
1D Temporal Convolutional Network (TCN) for Radar Micro-Doppler Spectrogram Classification
Processes 128x128 time-frequency micro-Doppler signatures across dilated causal convolutions.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class Chomp1d(nn.Module):
    """Removes right-padding to enforce causality in 1D convolutions."""
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """Residual Temporal Block with dilated causal convolution, BatchNorm, and ReLU."""
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.bn1 = nn.BatchNorm1d(n_outputs)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.bn2 = nn.BatchNorm1d(n_outputs)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.bn1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.bn2, self.relu2, self.dropout2
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class RadarTCNClassifier(nn.Module):
    """
    TCN Architecture for 128x128 Radar Spectrograms.
    Input shape: (Batch, 128, 128) - treated as 128 frequency channels over 128 time steps.
    Output: 12-class probability distribution p_R.
    """
    def __init__(self, num_freq_channels=128, num_classes=12, num_channels=[128, 128, 128, 128, 128, 128], kernel_size=3, dropout=0.2):
        super(RadarTCNClassifier, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i # 1, 2, 4, 8, 16, 32
            in_channels = num_freq_channels if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            padding = (kernel_size - 1) * dilation_size
            layers.append(
                TemporalBlock(in_channels, out_channels, kernel_size, stride=1,
                              dilation=dilation_size, padding=padding, dropout=dropout)
            )

        self.tcn = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(num_channels[-1], num_classes)

    def forward(self, x):
        # x: (B, 128, 128)
        if x.dim() == 4 and x.size(1) == 1:
            x = x.squeeze(1) # (B, 128, 128)
        
        tcn_out = self.tcn(x) # (B, 128, 128)
        pooled = self.global_pool(tcn_out).squeeze(-1) # (B, 128)
        logits = self.fc(pooled) # (B, 12)
        probs = F.softmax(logits, dim=-1)
        return logits, probs


if __name__ == "__main__":
    model = RadarTCNClassifier()
    dummy_input = torch.randn(4, 128, 128)
    logits, probs = model(dummy_input)
    print("Radar TCN Model successfully executed.")
    print("  Logits shape:", logits.shape)
    print("  Probs shape:", probs.shape)
