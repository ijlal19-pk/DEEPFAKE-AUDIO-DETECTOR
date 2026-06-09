"""Unit tests for the FastAPI endpoints."""

import pytest
import sys
import os
import io
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.main import app

client = TestClient(app)


def create_test_wav(duration=2.0, sr=16000):
    """Create a test WAV file in memory."""
    n_samples = int(sr * duration)
    t = np.linspace(0, duration, n_samples, dtype=np.float32)
    audio = 0.3 * np.sin(2 * np.pi * 440 * t)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format='WAV')
    buf.seek(0)
    return buf


class TestHealthEndpoint:
    """Tests for the /api/health endpoint."""

    def test_health_returns_200(self):
        """Health check should return 200."""
        response = client.get("/api/health")
        assert response.status_code == 200

    def test_health_response_content(self):
        """Health check should return expected fields."""
        response = client.get("/api/health")
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"
        assert "model_loaded" in data

    def test_health_model_loaded(self):
        """Health check should indicate model is loaded."""
        response = client.get("/api/health")
        data = response.json()
        assert data["model_loaded"] is True


class TestRootEndpoint:
    """Tests for the root endpoint."""

    def test_root_returns_200(self):
        """Root should return 200."""
        response = client.get("/")
        assert response.status_code == 200

    def test_root_has_info(self):
        """Root should return API info."""
        response = client.get("/")
        data = response.json()
        assert "message" in data


class TestPredictEndpoint:
    """Tests for the /api/predict endpoint."""

    def test_predict_valid_wav(self):
        """Prediction with valid WAV should return 200."""
        wav_buf = create_test_wav()
        response = client.post(
            "/api/predict",
            files={"file": ("test.wav", wav_buf, "audio/wav")}
        )
        assert response.status_code == 200

    def test_predict_response_structure(self):
        """Prediction response should have expected structure."""
        wav_buf = create_test_wav()
        response = client.post(
            "/api/predict",
            files={"file": ("test.wav", wav_buf, "audio/wav")}
        )
        data = response.json()
        assert data["success"] is True
        assert "prediction" in data
        pred = data["prediction"]
        assert "label" in pred
        assert "confidence" in pred
        assert "is_fake" in pred
        assert "fake_probability" in pred
        assert "real_probability" in pred

    def test_predict_label_values(self):
        """Prediction label should be REAL or FAKE."""
        wav_buf = create_test_wav()
        response = client.post(
            "/api/predict",
            files={"file": ("test.wav", wav_buf, "audio/wav")}
        )
        data = response.json()
        assert data["prediction"]["label"] in ["REAL", "FAKE"]

    def test_predict_confidence_range(self):
        """Confidence should be between 0 and 100."""
        wav_buf = create_test_wav()
        response = client.post(
            "/api/predict",
            files={"file": ("test.wav", wav_buf, "audio/wav")}
        )
        data = response.json()
        conf = data["prediction"]["confidence"]
        assert 0 <= conf <= 100

    def test_predict_unsupported_format(self):
        """Unsupported file format should return 400."""
        response = client.post(
            "/api/predict",
            files={"file": ("test.txt", io.BytesIO(b"not audio"), "text/plain")}
        )
        assert response.status_code == 400

    def test_predict_empty_file(self):
        """Empty file should return 400."""
        response = client.post(
            "/api/predict",
            files={"file": ("test.wav", io.BytesIO(b""), "audio/wav")}
        )
        assert response.status_code == 400

    def test_predict_short_audio(self):
        """Very short audio should still work."""
        wav_buf = create_test_wav(duration=0.5)
        response = client.post(
            "/api/predict",
            files={"file": ("short.wav", wav_buf, "audio/wav")}
        )
        assert response.status_code == 200

    def test_predict_flac_extension_accepted(self):
        """FLAC extension should be accepted."""
        wav_buf = create_test_wav()
        # Create a valid audio file with .flac extension
        buf = io.BytesIO()
        audio = np.sin(np.linspace(0, 2 * np.pi * 440, 32000)).astype(np.float32)
        sf.write(buf, audio, 16000, format='FLAC')
        buf.seek(0)
        response = client.post(
            "/api/predict",
            files={"file": ("test.flac", buf, "audio/flac")}
        )
        assert response.status_code == 200


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
