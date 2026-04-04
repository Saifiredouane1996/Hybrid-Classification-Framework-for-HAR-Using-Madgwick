"""
HARLightNet: Lightweight Deep Learning Architecture for Human Activity Recognition
----------------------------------------------------------------------------------

This model is designed for efficient HAR using IMU data.

Key design principles:
- Low computational cost (depthwise separable convolutions)
- Multi-scale temporal modeling (dilated convolutions)
- Channel-wise feature recalibration (Squeeze-and-Excitation)
- Learnable temporal aggregation (Attention Pooling)

Input:
    x ∈ R^{B x C x T}
    B: batch size
    C: number of input channels (sensor features)
    T: temporal window length

Output:
    logits ∈ R^{B x num_classes}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. DEPTHWISE SEPARABLE CONVOLUTION BLOCK
# ============================================================

class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise Separable Convolution for 1D signals.

    This block decomposes standard convolution into:
    - Depthwise convolution (channel-wise filtering)
    - Pointwise convolution (channel mixing)

    Advantages:
    - Reduces parameters and FLOPs
    - Suitable for embedded / real-time HAR systems
    """

    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()

        padding = (kernel_size // 2) * dilation

        # Depthwise convolution: independent filtering per channel
        self.depthwise = nn.Conv1d(
            in_ch, in_ch,
            kernel_size=kernel_size,
            groups=in_ch,
            dilation=dilation,
            padding=padding
        )

        # Pointwise convolution: channel mixing
        self.pointwise = nn.Conv1d(in_ch, out_ch, kernel_size=1)

        self.bn = nn.BatchNorm1d(out_ch)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: (B, C, T)
        """
        x = self.depthwise(x)     # Temporal filtering per channel
        x = self.pointwise(x)     # Cross-channel interaction
        x = self.bn(x)
        x = self.activation(x)
        return self.dropout(x)


# ============================================================
# 2. SQUEEZE-AND-EXCITATION (SE) BLOCK
# ============================================================

class SEBlock(nn.Module):
    """
    Channel Attention Mechanism.

    Learns to reweight sensor channels dynamically based on global context.

    This is particularly useful in HAR because:
    - Different sensors (hand, chest, ankle) contribute unequally
    - Importance varies across activities
    """

    def __init__(self, channels, reduction=8):
        super().__init__()

        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        """
        x: (B, C, T)
        """

        # Global Average Pooling over time
        w = x.mean(dim=-1)   # (B, C)

        # Bottleneck transformation
        w = F.gelu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))  # (B, C)

        # Reshape for broadcasting
        w = w.unsqueeze(-1)  # (B, C, 1)

        # Channel-wise scaling
        return x * w


# ============================================================
# 3. ATTENTION-BASED TEMPORAL POOLING
# ============================================================

class AttentionPooling(nn.Module):
    """
    Learnable temporal aggregation.

    Instead of naive pooling (mean/max), this layer:
    - Assigns importance weights to each timestep
    - Learns which temporal segments are most informative
    """

    def __init__(self, in_dim):
        super().__init__()
        self.attn = nn.Linear(in_dim, 1)

    def forward(self, x):
        """
        x: (B, T, D)
        """

        # Compute attention weights
        weights = torch.softmax(self.attn(x), dim=1)  # (B, T, 1)

        # Weighted sum over time
        return (x * weights).sum(dim=1)  # (B, D)


# ============================================================
# 4. MAIN MODEL: HARLightNet
# ============================================================

class HARLightNet(nn.Module):
    """
    Lightweight HAR model combining:
    - Multi-scale temporal convolutions
    - Channel attention
    - Attention-based temporal pooling
    """

    def __init__(self, in_channels, num_classes,
                 hidden_dim=128, dropout=0.3):
        super().__init__()

        # ----------------------------------------------------
        # Multi-scale Temporal Feature Extraction
        # ----------------------------------------------------

        # Local temporal patterns
        self.block1 = DepthwiseSeparableConv(
            in_channels, hidden_dim,
            kernel_size=5,
            dropout=dropout
        )

        # Medium-range dependencies
        self.block2 = DepthwiseSeparableConv(
            hidden_dim, hidden_dim,
            kernel_size=3,
            dilation=2,
            dropout=dropout
        )

        # Long-range dependencies
        self.block3 = DepthwiseSeparableConv(
            hidden_dim, hidden_dim,
            kernel_size=3,
            dilation=4,
            dropout=dropout
        )

        # Channel attention
        self.se = SEBlock(hidden_dim)

        # ----------------------------------------------------
        # Feature Projection & Normalization
        # ----------------------------------------------------

        self.projection = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)

        # LayerNorm applied after temporal transpose
        self.norm = nn.LayerNorm(hidden_dim)

        # ----------------------------------------------------
        # Temporal Aggregation
        # ----------------------------------------------------

        self.pooling = AttentionPooling(hidden_dim)

        # ----------------------------------------------------
        # Classification Head
        # ----------------------------------------------------

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x, return_features=False):
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Shape: (B, C, T)
        return_features : bool
            If True, return latent representation instead of logits

        Returns
        -------
        logits or features
        """

        # Feature extraction
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        # Channel recalibration
        x = self.se(x)  # (B, C, T)

        # Projection + reshape for transformer-style processing
        x = self.projection(x)       # (B, C, T)
        x = x.transpose(1, 2)        # (B, T, D)

        x = self.norm(x)

        # Temporal aggregation
        features = self.pooling(x)   # (B, D)

        if return_features:
            return features

        # Classification
        logits = self.classifier(features)

        return logits
