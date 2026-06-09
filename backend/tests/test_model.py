"""Unit tests for the DeepfakeVoiceDetector model."""

import torch
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.model import DeepfakeVoiceDetector, ResidualBlock


class TestResidualBlock:
    """Tests for the ResidualBlock module."""

    def test_same_channels(self):
        """Test residual block with same input/output channels."""
        block = ResidualBlock(32, 32, stride=1)
        x = torch.randn(2, 32, 20, 63)
        out = block(x)
        assert out.shape == x.shape

    def test_different_channels(self):
        """Test residual block with channel expansion."""
        block = ResidualBlock(32, 64, stride=2)
        x = torch.randn(2, 32, 20, 63)
        out = block(x)
        assert out.shape == (2, 64, 10, 32)

    def test_stride_downsampling(self):
        """Test that stride=2 reduces spatial dimensions by half."""
        block = ResidualBlock(16, 16, stride=2)
        x = torch.randn(1, 16, 40, 128)
        out = block(x)
        assert out.shape[2] == 20
        assert out.shape[3] == 64


class TestDeepfakeVoiceDetector:
    """Tests for the DeepfakeVoiceDetector model."""

    def test_model_instantiation(self):
        """Test model can be created with default parameters."""
        model = DeepfakeVoiceDetector()
        assert model is not None

    def test_model_custom_params(self):
        """Test model with custom parameters."""
        model = DeepfakeVoiceDetector(
            n_mels=64,
            dropout_rate=0.5,
            channels=[16, 32, 64, 128]
        )
        assert model is not None

    def test_forward_pass_shape(self):
        """Test that forward pass produces correct output shape."""
        model = DeepfakeVoiceDetector()
        model.eval()
        # Input: [batch, 1, n_mels, time_frames]
        x = torch.randn(4, 1, 80, 251)  # 4-second audio at 16kHz
        with torch.no_grad():
            out = model(x)
        assert out.shape == (4, 1)

    def test_single_sample(self):
        """Test with a single sample."""
        model = DeepfakeVoiceDetector()
        model.eval()
        x = torch.randn(1, 1, 80, 251)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 1)

    def test_output_range_after_sigmoid(self):
        """Test that sigmoid output is in [0, 1] range."""
        model = DeepfakeVoiceDetector()
        model.eval()
        x = torch.randn(8, 1, 80, 251)
        with torch.no_grad():
            proba = model.predict_proba(x)
        assert torch.all(proba >= 0)
        assert torch.all(proba <= 1)

    def test_predict_proba(self):
        """Test predict_proba method."""
        model = DeepfakeVoiceDetector()
        model.eval()
        x = torch.randn(2, 1, 80, 251)
        with torch.no_grad():
            proba = model.predict_proba(x)
        assert proba.shape == (2, 1)
        assert proba.dtype == torch.float32

    def test_parameter_count(self):
        """Test that model has a reasonable number of parameters."""
        model = DeepfakeVoiceDetector()
        total_params = sum(p.numel() for p in model.parameters())
        # Should be between 100K and 10M params (reasonable for this architecture)
        assert total_params > 100_000
        assert total_params < 10_000_000

    def test_gradient_flow(self):
        """Test that gradients flow through the model."""
        model = DeepfakeVoiceDetector()
        model.train()
        x = torch.randn(2, 1, 80, 251)
        target = torch.tensor([[1.0], [0.0]])
        out = model(x)
        loss = torch.nn.BCEWithLogitsLoss()(out, target)
        loss.backward()
        # Check that gradients are not None
        for param in model.parameters():
            if param.requires_grad:
                assert param.grad is not None

    def test_variable_time_length(self):
        """Test model with different time lengths."""
        model = DeepfakeVoiceDetector()
        model.eval()
        for time_len in [100, 251, 500]:
            x = torch.randn(1, 1, 80, time_len)
            with torch.no_grad():
                out = model(x)
            assert out.shape == (1, 1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
