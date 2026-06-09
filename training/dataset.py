"""
PyTorch Dataset classes for loading all 3 deepfake voice datasets.
Handles ASVspoof2019 LA, Multi-TTS, and FoR datasets with unified interface.
"""

import os
import random
import numpy as np
import torch
import soundfile as sf
import librosa
from torch.utils.data import Dataset, ConcatDataset, WeightedRandomSampler
from training.config import (
    SAMPLE_RATE, MAX_SAMPLES, N_MELS, N_FFT, HOP_LENGTH,
    AUG_NOISE_LEVEL, AUG_TIME_MASK_MAX, AUG_FREQ_MASK_MAX, AUG_SPEED_RANGE,
    ASVSPOOF_TRAIN_FLAC, ASVSPOOF_DEV_FLAC, ASVSPOOF_EVAL_FLAC,
    ASVSPOOF_TRAIN_PROTOCOL, ASVSPOOF_DEV_PROTOCOL, ASVSPOOF_EVAL_PROTOCOL,
    MULTI_TTS_DIR, MULTI_TTS_FAKE_DIRS, MULTI_TTS_REAL_DIR,
    FOR_NORM_DIR, FOR_ORIGINAL_DIR, FOR_2SEC_DIR, FOR_REREC_DIR,
    SEED
)


import torchaudio

# Global torchaudio transform for faster CPU processing than librosa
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
    """Extract log-Mel spectrogram features from audio waveform using torchaudio."""
    audio_tensor = torch.FloatTensor(audio)
    mel_spec = _mel_transform(audio_tensor)
    log_mel = _amplitude_to_db(mel_spec)
    return log_mel.numpy()


def pad_or_truncate(audio, max_len=MAX_SAMPLES):
    """Pad with zeros or truncate audio to fixed length."""
    if len(audio) > max_len:
        # Random crop during training for variety
        start = random.randint(0, len(audio) - max_len)
        audio = audio[start:start + max_len]
    elif len(audio) < max_len:
        pad_len = max_len - len(audio)
        audio = np.pad(audio, (0, pad_len), mode='constant', constant_values=0)
    return audio


def load_audio(filepath, sr=SAMPLE_RATE):
    """Load audio file and resample to target sample rate."""
    try:
        audio, file_sr = sf.read(filepath, dtype='float32')
        # Convert stereo to mono if needed
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        # Resample if necessary
        if file_sr != sr:
            audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
        return audio
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None


class AudioAugmenter:
    """Applies data augmentation to audio waveforms."""

    def __init__(self, enabled=True):
        self.enabled = enabled

    def __call__(self, audio):
        if not self.enabled:
            return audio

        # Additive Gaussian noise (50% chance)
        if random.random() < 0.5:
            noise = np.random.randn(len(audio)) * AUG_NOISE_LEVEL
            audio = audio + noise.astype(np.float32)

        # Speed perturbation (time_stretch) removed because it causes severe CPU bottlenecks
        # during PyTorch DataLoader workers, preventing GPU utilization.

        # Volume perturbation (40% chance)
        if random.random() < 0.4:
            gain = random.uniform(0.7, 1.3)
            audio = audio * gain

        return audio


class SpecAugment:
    """Applies SpecAugment-style masking to spectrograms."""

    def __init__(self, enabled=True):
        self.enabled = enabled

    def __call__(self, spec):
        if not self.enabled:
            return spec

        spec = spec.copy()

        # Time masking
        if random.random() < 0.5:
            t = spec.shape[1]
            t_mask = random.randint(1, min(AUG_TIME_MASK_MAX, t // 4))
            t_start = random.randint(0, t - t_mask)
            spec[:, t_start:t_start + t_mask] = spec.min()

        # Frequency masking
        if random.random() < 0.5:
            f = spec.shape[0]
            f_mask = random.randint(1, min(AUG_FREQ_MASK_MAX, f // 4))
            f_start = random.randint(0, f - f_mask)
            spec[f_start:f_start + f_mask, :] = spec.min()

        return spec


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset 1: ASVspoof 2019 LA
# ═══════════════════════════════════════════════════════════════════════════════

class ASVspoofDataset(Dataset):
    """ASVspoof 2019 LA dataset with protocol-based labels."""

    def __init__(self, protocol_path, audio_dir, augment=False):
        self.audio_dir = audio_dir
        self.augmenter = AudioAugmenter(enabled=augment)
        self.spec_augment = SpecAugment(enabled=augment)
        self.samples = []

        # Parse protocol file
        with open(protocol_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    filename = parts[1]
                    label = 0 if parts[4] == 'bonafide' else 1  # 0=real, 1=fake
                    filepath = os.path.join(audio_dir, f"{filename}.flac")
                    if os.path.exists(filepath):
                        self.samples.append((filepath, label))

        print(f"ASVspoof: Loaded {len(self.samples)} samples from {audio_dir}")
        real = sum(1 for _, l in self.samples if l == 0)
        fake = sum(1 for _, l in self.samples if l == 1)
        print(f"  Real: {real}, Fake: {fake}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        audio = load_audio(filepath)
        if audio is None:
            audio = np.zeros(MAX_SAMPLES, dtype=np.float32)

        audio = pad_or_truncate(audio)
        audio = self.augmenter(audio)
        audio = pad_or_truncate(audio)  # Re-ensure length after augmentation

        mel = extract_mel_spectrogram(audio)
        mel = self.spec_augment(mel)

        mel_tensor = torch.FloatTensor(mel).unsqueeze(0)  # [1, n_mels, time]
        label_tensor = torch.FloatTensor([label])

        return mel_tensor, label_tensor


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset 2: Multi-TTS Dataset
# ═══════════════════════════════════════════════════════════════════════════════

class MultiTTSDataset(Dataset):
    """Multi-source TTS dataset with directory-based labels."""

    def __init__(self, augment=False):
        self.augmenter = AudioAugmenter(enabled=augment)
        self.spec_augment = SpecAugment(enabled=augment)
        self.samples = []

        # Load real samples
        if os.path.exists(MULTI_TTS_REAL_DIR):
            for f in os.listdir(MULTI_TTS_REAL_DIR):
                if f.endswith(('.wav', '.flac', '.mp3', '.ogg')):
                    self.samples.append(
                        (os.path.join(MULTI_TTS_REAL_DIR, f), 0)  # 0=real
                    )

        # Load fake samples from all TTS system directories
        for fake_dir in MULTI_TTS_FAKE_DIRS:
            if os.path.exists(fake_dir):
                for f in os.listdir(fake_dir):
                    if f.endswith(('.wav', '.flac', '.mp3', '.ogg')):
                        self.samples.append(
                            (os.path.join(fake_dir, f), 1)  # 1=fake
                        )

        print(f"MultiTTS: Loaded {len(self.samples)} samples")
        real = sum(1 for _, l in self.samples if l == 0)
        fake = sum(1 for _, l in self.samples if l == 1)
        print(f"  Real: {real}, Fake: {fake}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        audio = load_audio(filepath)
        if audio is None:
            audio = np.zeros(MAX_SAMPLES, dtype=np.float32)

        audio = pad_or_truncate(audio)
        audio = self.augmenter(audio)
        audio = pad_or_truncate(audio)

        mel = extract_mel_spectrogram(audio)
        mel = self.spec_augment(mel)

        mel_tensor = torch.FloatTensor(mel).unsqueeze(0)
        label_tensor = torch.FloatTensor([label])

        return mel_tensor, label_tensor


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset 3: FoR (Fake-or-Real)
# ═══════════════════════════════════════════════════════════════════════════════

class FoRDataset(Dataset):
    """Fake-or-Real dataset with folder-based labels."""

    def __init__(self, split='training', augment=False):
        self.augmenter = AudioAugmenter(enabled=augment)
        self.spec_augment = SpecAugment(enabled=augment)
        self.samples = []

        # Collect from all FoR subdatasets
        for base_dir in [FOR_NORM_DIR, FOR_ORIGINAL_DIR, FOR_2SEC_DIR, FOR_REREC_DIR]:
            split_dir = os.path.join(base_dir, split)
            if not os.path.exists(split_dir):
                continue

            # Check for fake/real subdirectories
            for label_name in ['real', 'fake']:
                label_dir = os.path.join(split_dir, label_name)
                if os.path.exists(label_dir):
                    label = 0 if label_name == 'real' else 1
                    for f in os.listdir(label_dir):
                        if f.endswith(('.wav', '.flac', '.mp3', '.ogg')):
                            self.samples.append(
                                (os.path.join(label_dir, f), label)
                            )

        print(f"FoR ({split}): Loaded {len(self.samples)} samples")
        real = sum(1 for _, l in self.samples if l == 0)
        fake = sum(1 for _, l in self.samples if l == 1)
        print(f"  Real: {real}, Fake: {fake}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        audio = load_audio(filepath)
        if audio is None:
            audio = np.zeros(MAX_SAMPLES, dtype=np.float32)

        audio = pad_or_truncate(audio)
        audio = self.augmenter(audio)
        audio = pad_or_truncate(audio)

        mel = extract_mel_spectrogram(audio)
        mel = self.spec_augment(mel)

        mel_tensor = torch.FloatTensor(mel).unsqueeze(0)
        label_tensor = torch.FloatTensor([label])

        return mel_tensor, label_tensor


# ═══════════════════════════════════════════════════════════════════════════════
# Combined Dataset Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def get_combined_train_dataset():
    """Create combined training dataset from all 3 sources."""
    datasets = []

    # Dataset 1: ASVspoof train
    if os.path.exists(ASVSPOOF_TRAIN_PROTOCOL):
        datasets.append(ASVspoofDataset(
            ASVSPOOF_TRAIN_PROTOCOL, ASVSPOOF_TRAIN_FLAC, augment=True
        ))

    # Dataset 2: Multi-TTS (all used for training)
    multi_tts = MultiTTSDataset(augment=True)
    if len(multi_tts) > 0:
        datasets.append(multi_tts)

    # Dataset 3: FoR training split
    for_train = FoRDataset(split='training', augment=True)
    if len(for_train) > 0:
        datasets.append(for_train)

    combined = ConcatDataset(datasets)
    print(f"\nTotal training samples: {len(combined)}")
    return combined


def get_combined_val_dataset():
    """Create combined validation dataset."""
    datasets = []

    # Dataset 1: ASVspoof dev
    if os.path.exists(ASVSPOOF_DEV_PROTOCOL):
        datasets.append(ASVspoofDataset(
            ASVSPOOF_DEV_PROTOCOL, ASVSPOOF_DEV_FLAC, augment=False
        ))

    # Dataset 3: FoR validation split
    for_val = FoRDataset(split='validation', augment=False)
    if len(for_val) > 0:
        datasets.append(for_val)

    combined = ConcatDataset(datasets)
    print(f"\nTotal validation samples: {len(combined)}")
    return combined


def get_combined_test_dataset():
    """Create combined test dataset."""
    datasets = []

    # Dataset 1: ASVspoof eval
    if os.path.exists(ASVSPOOF_EVAL_PROTOCOL):
        datasets.append(ASVspoofDataset(
            ASVSPOOF_EVAL_PROTOCOL, ASVSPOOF_EVAL_FLAC, augment=False
        ))

    # Dataset 3: FoR testing split
    for_test = FoRDataset(split='testing', augment=False)
    if len(for_test) > 0:
        datasets.append(for_test)

    combined = ConcatDataset(datasets)
    print(f"\nTotal test samples: {len(combined)}")
    return combined


def get_weighted_sampler(dataset):
    """Create weighted random sampler for class-balanced training."""
    labels = []
    for i in range(len(dataset)):
        _, label = dataset[i]
        labels.append(int(label.item()))

    class_counts = [0, 0]
    for l in labels:
        class_counts[l] += 1

    # Inverse frequency weighting
    if class_counts[0] == 0 or class_counts[1] == 0:
        return None

    weights = [1.0 / class_counts[l] for l in labels]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    return sampler
