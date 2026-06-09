"""
Audio utility functions for feature extraction and preprocessing.
"""

import numpy as np
import soundfile as sf
import librosa
from app.config import SAMPLE_RATE, MAX_SAMPLES, N_MELS, N_FFT, HOP_LENGTH


def load_audio_from_file(filepath, sr=SAMPLE_RATE):
    """Load audio from a file path."""
    audio, file_sr = sf.read(filepath, dtype='float32')
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if file_sr != sr:
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
    return audio


def load_audio_from_bytes(audio_bytes, sr=SAMPLE_RATE):
    """Load audio from bytes (uploaded file)."""
    import io
    audio, file_sr = sf.read(io.BytesIO(audio_bytes), dtype='float32')
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if file_sr != sr:
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
    return audio


def pad_or_truncate(audio, max_len=MAX_SAMPLES):
    """Pad or truncate audio to fixed length."""
    if len(audio) > max_len:
        # Center crop for inference
        start = (len(audio) - max_len) // 2
        audio = audio[start:start + max_len]
    elif len(audio) < max_len:
        pad_len = max_len - len(audio)
        audio = np.pad(audio, (0, pad_len), mode='constant', constant_values=0)
    return audio


import torch
import torchaudio

_mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS,
    f_min=20,
    f_max=8000
)
_amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

def extract_mel_spectrogram(audio, sr=SAMPLE_RATE):
    """Extract log-Mel spectrogram from audio waveform using torchaudio."""
    audio_tensor = torch.FloatTensor(audio)
    mel_spec = _mel_transform(audio_tensor)
    log_mel = _amplitude_to_db(mel_spec)
    return log_mel.numpy()


def preprocess_audio(audio_bytes, sr=SAMPLE_RATE):
    """Full preprocessing pipeline: load -> pad/truncate -> mel spectrogram."""
    audio = load_audio_from_bytes(audio_bytes, sr)
    audio = pad_or_truncate(audio)
    mel = extract_mel_spectrogram(audio, sr)
    return mel, audio


def get_audio_duration(audio, sr=SAMPLE_RATE):
    """Get audio duration in seconds."""
    return len(audio) / sr
