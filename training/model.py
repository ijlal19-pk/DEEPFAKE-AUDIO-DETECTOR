"""
ResNet-based 1D CNN model for deepfake voice detection.
Uses Mel spectrogram input and outputs a binary classification score.
"""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Residual block with 2 conv layers and skip connection."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # Skip connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1,
                    stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        out = self.relu(out)
        return out


class DeepfakeVoiceDetector(nn.Module):
    """
    ResNet-based CNN for deepfake voice detection.

    Input: Mel spectrogram [batch, 1, n_mels, time_frames]
    Output: Probability of being fake [batch, 1]
    """

    def __init__(self, n_mels=80, dropout_rate=0.3, channels=None):
        super().__init__()

        if channels is None:
            channels = [32, 64, 128, 256]

        # Initial convolution
        self.conv_input = nn.Sequential(
            nn.Conv2d(1, channels[0], kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # Residual blocks
        self.layer1 = self._make_layer(channels[0], channels[0], num_blocks=2, stride=1)
        self.layer2 = self._make_layer(channels[0], channels[1], num_blocks=2, stride=2)
        self.layer3 = self._make_layer(channels[1], channels[2], num_blocks=2, stride=2)
        self.layer4 = self._make_layer(channels[2], channels[3], num_blocks=2, stride=2)

        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(channels[3], 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1)
        )

        # Initialize weights
        self._initialize_weights()

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = [ResidualBlock(in_channels, out_channels, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Forward pass.
        Args:
            x: Mel spectrogram tensor [batch, 1, n_mels, time_frames]
        Returns:
            logits: Raw logits [batch, 1] (apply sigmoid for probability)
        """
        x = self.conv_input(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def predict_proba(self, x):
        """Get probability of being fake."""
        logits = self.forward(x)
        return torch.sigmoid(logits)
