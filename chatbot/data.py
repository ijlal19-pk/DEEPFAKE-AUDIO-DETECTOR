# Project context that gets injected into the Gemini system prompt
# This provides the AI with accurate information about the PFAI project

PROJECT_CONTEXT = """
PROJECT NAME: PFAI Project — Deepfake Voice Detector

DESCRIPTION:
A full-stack AI-powered deepfake voice detection system that identifies AI-generated (fake) speech from real human speech. Built with a custom-trained ResNet CNN model, FastAPI backend, and React frontend.

ARCHITECTURE:
- Frontend: React (Vite) — a modern web UI for uploading audio and viewing results
- Backend: FastAPI — handles API requests and audio processing
- AI Model: ResNet-based 2D CNN (4 residual blocks) trained with PyTorch
- Audio Processing: librosa for feature extraction
- Chatbot: Gemini-powered support assistant (this system)

MODEL DETAILS:
- Architecture: ResNet-based 2D CNN with 4 residual blocks
- Input: Log-Mel spectrogram (80 bands × time frames)
- Output: Binary classification (Real vs Fake)
- Parameters: ~2.5M trainable parameters
- Anti-overfitting measures: Early stopping, dropout (0.3), weight decay, data augmentation, cosine annealing learning rate scheduler

DATASETS USED FOR TRAINING:
1. ASVspoof 2019 LA — TTS/VC attacks, ~120K+ samples (academic benchmark)
2. Multi-TTS — Modern AI voices from OpenAI, VALLE, xTTS, etc., ~5K+ samples
3. FoR (Fake-or-Real) — Mixed sources, ~10K+ community dataset

SUPPORTED AUDIO FORMATS:
- WAV and MP3 audio formats are supported for deepfake analysis

AUDIO ANALYSIS:
- Feature extraction uses Mel-Frequency Cepstral Coefficients (MFCCs) and log-Mel spectrograms
- Analysis usually takes only a few seconds depending on file length

ACCURACY:
- The model aims for high accuracy, trained on diverse datasets including ASVspoof
- Results can vary depending on audio quality and sophistication of the deepfake
- Like any AI system, there can be false positives (real voice flagged as AI) or false negatives (AI voice flagged as real)

PRIVACY:
- Uploaded audio files are processed in memory for detection
- Files are NOT permanently stored on the servers
- User privacy is a priority

SUPPORTED LANGUAGES:
- The detector focuses on audio features rather than specific languages
- It should work on speech in any language
- Primarily trained on English datasets

API ENDPOINTS:
- GET /api/health — Health check
- POST /api/predict — Upload audio for deepfake detection
- GET /docs — Swagger API documentation

PREREQUISITES:
- Python 3.10+
- Node.js 18+
- NVIDIA GPU recommended for training (RTX 4060 or similar)

PURPOSE:
This project aims to combat misinformation and fraud by providing a reliable tool to distinguish authentic human voices from AI-generated speech.

CREATORS:
Built as part of the PFAI Project to explore and tackle the growing challenge of AI-generated audio.
"""
