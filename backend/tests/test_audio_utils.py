"""Unit tests for audio utility functions."""

import numpy as np
import pytest
import sys
import os
import struct
import io

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.audio_utils import (
    pad_or_truncate, extract_mel_spectrogram, load_audio_from_bytes,
    preprocess_audio, get_audio_duration
)
from app.config import SAMPLE_RATE, MAX_SAMPLES, N_MELS


def create_test_wav_bytes(duration=2.0, sr=16000, freq=440):
    """Create synthetic WAV file bytes for testing."""
    n_samples = int(sr * duration)
    t = np.linspace(0, duration, n_samples, dtype=np.float32)
    audio = 0.5 * np.sin(2 * np.pi * freq * t)

    # Create WAV bytes
    buf = io.BytesIO()
    import soundfile as sf
    sf.write(buf, audio, sr, format='WAV')
    buf.seek(0)
    return buf.read()


class TestPadOrTruncate:
    """Tests for pad_or_truncate function."""

    def test_exact_length(self):
        """Audio at exact max length should be unchanged."""
        audio = np.random.randn(MAX_SAMPLES).astype(np.float32)
        result = pad_or_truncate(audio)
        assert len(result) == MAX_SAMPLES

    def test_short_audio_padded(self):
        """Short audio should be zero-padded."""
        audio = np.ones(1000, dtype=np.float32)
        result = pad_or_truncate(audio)
        assert len(result) == MAX_SAMPLES
        assert np.all(result[:1000] == 1.0)
        assert np.all(result[1000:] == 0.0)

    def test_long_audio_truncated(self):
        """Long audio should be truncated."""
        audio = np.ones(MAX_SAMPLES * 2, dtype=np.float32)
        result = pad_or_truncate(audio)
        assert len(result) == MAX_SAMPLES

    def test_empty_audio(self):
        """Empty audio should be all zeros."""
        audio = np.array([], dtype=np.float32)
        result = pad_or_truncate(audio)
        assert len(result) == MAX_SAMPLES
        assert np.all(result == 0.0)

    def test_custom_max_length(self):
        """Test with custom max length."""
        audio = np.ones(500, dtype=np.float32)
        result = pad_or_truncate(audio, max_len=1000)
        assert len(result) == 1000


class TestExtractMelSpectrogram:
    """Tests for extract_mel_spectrogram function."""

    def test_output_shape(self):
        """Test Mel spectrogram has correct shape."""
        audio = np.random.randn(MAX_SAMPLES).astype(np.float32)
        mel = extract_mel_spectrogram(audio)
        assert mel.shape[0] == N_MELS  # n_mels bands
        assert mel.shape[1] > 0        # time frames

    def test_output_type(self):
        """Test output is numpy array."""
        audio = np.random.randn(MAX_SAMPLES).astype(np.float32)
        mel = extract_mel_spectrogram(audio)
        assert isinstance(mel, np.ndarray)

    def test_silent_audio(self):
        """Test with silent audio (all zeros)."""
        audio = np.zeros(MAX_SAMPLES, dtype=np.float32)
        mel = extract_mel_spectrogram(audio)
        assert mel.shape[0] == N_MELS

    def test_sine_wave(self):
        """Test with a known sine wave."""
        t = np.linspace(0, 4, MAX_SAMPLES, dtype=np.float32)
        audio = np.sin(2 * np.pi * 440 * t)  # 440 Hz sine
        mel = extract_mel_spectrogram(audio)
        assert mel.shape[0] == N_MELS


class TestLoadAudioFromBytes:
    """Tests for loading audio from bytes."""

    def test_load_wav(self):
        """Test loading a WAV file from bytes."""
        wav_bytes = create_test_wav_bytes(duration=1.0)
        audio = load_audio_from_bytes(wav_bytes)
        assert isinstance(audio, np.ndarray)
        assert len(audio) > 0

    def test_sample_rate(self):
        """Test audio is resampled to target sample rate."""
        wav_bytes = create_test_wav_bytes(duration=1.0, sr=44100)
        audio = load_audio_from_bytes(wav_bytes, sr=16000)
        expected_len = 16000  # 1 second at 16kHz
        assert abs(len(audio) - expected_len) < 100  # Allow small tolerance


class TestPreprocessAudio:
    """Tests for the full preprocessing pipeline."""

    def test_pipeline_output(self):
        """Test that pipeline returns mel and audio."""
        wav_bytes = create_test_wav_bytes(duration=2.0)
        mel, audio = preprocess_audio(wav_bytes)
        assert mel.shape[0] == N_MELS
        assert len(audio) == MAX_SAMPLES

    def test_pipeline_short_audio(self):
        """Test pipeline with very short audio."""
        wav_bytes = create_test_wav_bytes(duration=0.5)
        mel, audio = preprocess_audio(wav_bytes)
        assert len(audio) == MAX_SAMPLES  # Should be padded


class TestGetAudioDuration:
    """Tests for audio duration calculation."""

    def test_duration(self):
        """Test duration calculation."""
        audio = np.zeros(SAMPLE_RATE * 3, dtype=np.float32)
        duration = get_audio_duration(audio)
        assert duration == 3.0

    def test_zero_length(self):
        """Test with zero-length audio."""
        audio = np.array([], dtype=np.float32)
        duration = get_audio_duration(audio)
        assert duration == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
