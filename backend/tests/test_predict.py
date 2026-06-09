"""Unit tests for the prediction pipeline."""

import pytest
import sys
import os
import io
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.predict import VoicePredictor, get_predictor


def create_test_wav_bytes(duration=2.0, sr=16000, freq=440):
    """Create synthetic WAV bytes for testing."""
    n_samples = int(sr * duration)
    t = np.linspace(0, duration, n_samples, dtype=np.float32)
    audio = 0.5 * np.sin(2 * np.pi * freq * t)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format='WAV')
    buf.seek(0)
    return buf.read()


class TestVoicePredictor:
    """Tests for VoicePredictor class."""

    def test_predictor_creation(self):
        """Test predictor can be instantiated."""
        predictor = VoicePredictor()
        assert predictor.model is not None

    def test_predict_returns_dict(self):
        """Test prediction returns a dictionary."""
        predictor = VoicePredictor()
        wav_bytes = create_test_wav_bytes()
        result = predictor.predict(wav_bytes)
        assert isinstance(result, dict)

    def test_predict_has_required_keys(self):
        """Test prediction result has all required keys."""
        predictor = VoicePredictor()
        wav_bytes = create_test_wav_bytes()
        result = predictor.predict(wav_bytes)
        required_keys = ['label', 'confidence', 'is_fake',
                        'fake_probability', 'real_probability', 'audio_duration']
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_predict_label_type(self):
        """Test label is a string."""
        predictor = VoicePredictor()
        wav_bytes = create_test_wav_bytes()
        result = predictor.predict(wav_bytes)
        assert isinstance(result['label'], str)
        assert result['label'] in ['REAL', 'FAKE']

    def test_predict_probabilities_sum(self):
        """Test that fake + real probabilities equal 100."""
        predictor = VoicePredictor()
        wav_bytes = create_test_wav_bytes()
        result = predictor.predict(wav_bytes)
        total = result['fake_probability'] + result['real_probability']
        assert abs(total - 100.0) < 0.1  # Allow small floating point error

    def test_predict_confidence_positive(self):
        """Test confidence is positive."""
        predictor = VoicePredictor()
        wav_bytes = create_test_wav_bytes()
        result = predictor.predict(wav_bytes)
        assert result['confidence'] >= 0

    def test_predict_different_durations(self):
        """Test prediction works with different audio durations."""
        predictor = VoicePredictor()
        for duration in [0.5, 1.0, 2.0, 4.0]:
            wav_bytes = create_test_wav_bytes(duration=duration)
            result = predictor.predict(wav_bytes)
            assert result['label'] in ['REAL', 'FAKE']


class TestGetPredictor:
    """Tests for the get_predictor singleton."""

    def test_singleton(self):
        """Test that get_predictor returns same instance."""
        p1 = get_predictor()
        p2 = get_predictor()
        assert p1 is p2

    def test_predictor_has_model(self):
        """Test that predictor has a loaded model."""
        predictor = get_predictor()
        assert predictor.model is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
