"""
Training configuration for Deepfake Voice Detector.
Supports 3 datasets: ASVspoof2019 LA, Multi-TTS, and FoR (Fake-or-Real).
"""

import os

# ─── Base Paths ───────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ─── Dataset 1: ASVspoof 2019 LA ─────────────────────────────────────────────
ASVSPOOF_DIR = os.path.join(DATASET_DIR, "dataset_1", "LA", "LA")
ASVSPOOF_TRAIN_FLAC = os.path.join(ASVSPOOF_DIR, "ASVspoof2019_LA_train", "flac")
ASVSPOOF_DEV_FLAC = os.path.join(ASVSPOOF_DIR, "ASVspoof2019_LA_dev", "flac")
ASVSPOOF_EVAL_FLAC = os.path.join(ASVSPOOF_DIR, "ASVspoof2019_LA_eval", "flac")
ASVSPOOF_TRAIN_PROTOCOL = os.path.join(
    ASVSPOOF_DIR, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.train.trn.txt"
)
ASVSPOOF_DEV_PROTOCOL = os.path.join(
    ASVSPOOF_DIR, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.dev.trl.txt"
)
ASVSPOOF_EVAL_PROTOCOL = os.path.join(
    ASVSPOOF_DIR, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt"
)

# ─── Dataset 2: Multi-TTS (OpenAI, FlashSpeech, VALLE, etc.) ─────────────────
MULTI_TTS_DIR = os.path.join(DATASET_DIR, "dataset_2")
MULTI_TTS_FAKE_DIRS = [
    os.path.join(MULTI_TTS_DIR, d)
    for d in [
        "FlashSpeech", "NaturalSpeech3", "OpenAI", "PromptTTS2",
        "VALLE", "VoiceBox", "seedtts_files", "xTTS"
    ]
]
MULTI_TTS_REAL_DIR = os.path.join(MULTI_TTS_DIR, "real_samples")

# ─── Dataset 3: FoR (Fake-or-Real) ───────────────────────────────────────────
FOR_DIR = os.path.join(DATASET_DIR, "dataset_3")
# Use for-norm and for-original (both have training/validation/testing splits)
FOR_NORM_DIR = os.path.join(FOR_DIR, "for-norm", "for-norm")
FOR_ORIGINAL_DIR = os.path.join(FOR_DIR, "for-original", "for-original")
FOR_2SEC_DIR = os.path.join(FOR_DIR, "for-2sec", "for-2seconds")
FOR_REREC_DIR = os.path.join(FOR_DIR, "for-rerec", "for-rerecorded")

# ─── Audio Processing ────────────────────────────────────────────────────────
SAMPLE_RATE = 16000          # Hz - standard for speech processing
MAX_AUDIO_LENGTH = 4.0       # seconds
MAX_SAMPLES = int(SAMPLE_RATE * MAX_AUDIO_LENGTH)  # 64000 samples

# ─── Feature Extraction ──────────────────────────────────────────────────────
N_MELS = 80                  # Number of Mel bands
N_FFT = 1024                 # FFT window size
HOP_LENGTH = 256             # Hop length for STFT
N_MFCC = 40                  # Number of MFCC coefficients

# ─── Model Architecture ──────────────────────────────────────────────────────
MODEL_NAME = "deepfake_voice_detector"
NUM_CLASSES = 1              # Binary classification (sigmoid output)
DROPOUT_RATE = 0.3
CHANNELS = [32, 64, 128, 256]  # ResNet block channels

# ─── Training Hyperparameters ─────────────────────────────────────────────────
BATCH_SIZE = 64
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4          # L2 regularization
LR_MIN = 1e-6               # Minimum LR for cosine annealing

# ─── Anti-Overfitting ────────────────────────────────────────────────────────
EARLY_STOPPING_PATIENCE = 7  # Stop if no improvement for N epochs
LABEL_SMOOTHING = 0.05       # Slight label smoothing

# ─── Data Augmentation ───────────────────────────────────────────────────────
AUG_NOISE_LEVEL = 0.005      # Additive noise amplitude
AUG_TIME_MASK_MAX = 50       # Max frames to mask (SpecAugment)
AUG_FREQ_MASK_MAX = 10       # Max frequency bands to mask
AUG_SPEED_RANGE = (0.9, 1.1) # Speed perturbation range

# ─── Data Split Ratios (for datasets without predefined splits) ───────────────
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# ─── Misc ─────────────────────────────────────────────────────────────────────
NUM_WORKERS = 4              # DataLoader workers
SEED = 42                    # Random seed for reproducibility
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "best_model.pth")
