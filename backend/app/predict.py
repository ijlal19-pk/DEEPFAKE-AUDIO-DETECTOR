"""
Prediction logic for deepfake voice detection.
Handles model loading, inference, and result formatting.
"""

import torch
import numpy as np
from app.model import DeepfakeVoiceDetector
from app.audio_utils import preprocess_audio
from app.config import MODEL_PATH, N_MELS, DROPOUT_RATE, CHANNELS, CONFIDENCE_THRESHOLD


class VoicePredictor:
    """Manages model loading and inference for voice deepfake detection."""

    def __init__(self):
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_model()

    def _load_model(self):
        """Load the trained model from checkpoint."""
        self.model = DeepfakeVoiceDetector(
            n_mels=N_MELS,
            dropout_rate=DROPOUT_RATE,
            channels=CHANNELS
        ).to(self.device)

        try:
            checkpoint = torch.load(MODEL_PATH, map_location=self.device, weights_only=True)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            print(f"Model loaded successfully from {MODEL_PATH}")
            print(f"  Trained epoch: {checkpoint.get('epoch', 'N/A')}")
            print(f"  Val accuracy: {checkpoint.get('val_acc', 'N/A')}")
        except FileNotFoundError:
            print(f"Warning: Model not found at {MODEL_PATH}. Using untrained model.")
            self.model.eval()
        except Exception as e:
            print(f"Error loading model: {e}. Using untrained model.")
            self.model.eval()

    def predict(self, audio_bytes):
        """
        Run prediction on audio bytes.

        Returns:
            dict with keys: label, confidence, is_fake, details
        """
        # Preprocess audio
        mel, raw_audio = preprocess_audio(audio_bytes)

        # Convert to tensor
        mel_tensor = torch.FloatTensor(mel).unsqueeze(0).unsqueeze(0).to(self.device)

        # Run inference
        with torch.no_grad():
            logits = self.model(mel_tensor)
            probability = torch.sigmoid(logits).item()

        is_fake = probability > CONFIDENCE_THRESHOLD
        label = "FAKE" if is_fake else "REAL"
        confidence = probability if is_fake else (1 - probability)

        return {
            "label": label,
            "confidence": round(confidence * 100, 2),
            "is_fake": is_fake,
            "fake_probability": round(probability * 100, 2),
            "real_probability": round((1 - probability) * 100, 2),
            "audio_duration": round(len(raw_audio) / 16000, 2),
        }


# Global predictor instance
_predictor = None


def get_predictor():
    """Get or create the global predictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = VoicePredictor()
    return _predictor
