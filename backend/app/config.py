"""
Backend configuration constants.
"""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_DIR = os.path.dirname(BASE_DIR)
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")

# Audio processing settings (must match training)
SAMPLE_RATE = 16000
MAX_AUDIO_LENGTH = 4.0
MAX_SAMPLES = int(SAMPLE_RATE * MAX_AUDIO_LENGTH)
N_MELS = 80
N_FFT = 1024
HOP_LENGTH = 256

# Model architecture (must match training)
DROPOUT_RATE = 0.3
CHANNELS = [32, 64, 128, 256]

# API settings
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
ALLOWED_EXTENSIONS = {'.wav', '.flac', '.mp3', '.ogg', '.m4a', '.wma', '.aac'}
CONFIDENCE_THRESHOLD = 0.5
