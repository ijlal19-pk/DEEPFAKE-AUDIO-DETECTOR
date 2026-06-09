# 🎤 Deepfake Voice Detector & AI Support Chatbot

A full-stack AI-powered system that identifies AI-generated (fake) speech from real human speech. Built with a custom-trained ResNet CNN model, a FastAPI backend, a React frontend, and an integrated AI support chatbot for semantic query matching and escalation tracking.

## 🏗️ Architecture

```text
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│   React UI  │────▶│  FastAPI API  │────▶│  PyTorch Model  │
│  (Vite)     │◀────│  (Backend)   │◀────│  (ResNet CNN)   │
└─────────────┘     └──────────────┘     └─────────────────┘
       │                   │
       │            ┌──────┴──────┐
       │            │   Audio     │
       │            │ Processing  │
       │            │ (librosa)   │
       │            └─────────────┘
       ▼
┌──────────────┐    ┌─────────────────┐
│ Chatbot API  │───▶│    AI Engine    │
│  (FastAPI)   │◀───│(Semantic Match) │
└──────────────┘    └─────────────────┘
       │
       ▼
┌──────────────┐
│ SQLite DB    │
│(Chat Logs)   │
└──────────────┘
```

## 📊 Datasets Used (Training)

The deepfake detection model is trained on **3 diverse datasets** for robust detection:

| Dataset            | Type             | Samples | Source                    |
| ------------------ | ---------------- | ------- | ------------------------- |
| ASVspoof 2019 LA   | TTS/VC attacks   | ~120K+  | Academic benchmark        |
| Multi-TTS          | Modern AI voices | ~5K+    | OpenAI, VALLE, xTTS, etc. |
| FoR (Fake-or-Real) | Mixed sources    | ~10K+   | Community dataset         |

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+
- NVIDIA GPU (recommended for training)

### 1. Setup Virtual Environment

```bash
cd "Deepfake-Audio_Detector"
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Run All Services (Recommended)

You can launch the Frontend, Main Backend, and Chatbot Backend simultaneously using the provided batch script on Windows:

```bash
run_all.bat
```

### 3. Run Services Individually

**Main Backend (Deepfake Detection)**
```bash
cd backend
..\venv\Scripts\uvicorn app.main:app --reload --port 8000
# API docs available at: http://localhost:8000/docs
```

**Chatbot Backend**
```bash
cd chatbot
..\venv\Scripts\uvicorn main:app --reload --port 8001
# API docs available at: http://localhost:8001/docs
```

**Frontend**
```bash
cd frontend
npm install
npm run dev
# Frontend available at: http://localhost:5173
```

### 4. Train & Evaluate the Model

**Train:**
```bash
python -m training.train_model
```
Training will:
- Load all 3 datasets automatically
- Train on GPU if available (RTX 4060 recommended)
- Apply anti-overfitting measures (early stopping, dropout, augmentation)
- Save best model to `models/best_model.pth`

**Evaluate:**
```bash
python -m training.evaluate
```

## 🧪 Running Tests

```bash
cd backend
python -m pytest tests/ -v
```

## 📁 Project Structure

```text
Deepfake-Audio_Detector/
├── Dataset/                    # Training datasets (ASVspoof, Multi-TTS, FoR)
├── training/                   # Model training code
│   ├── config.py              # Hyperparameters & paths
│   ├── dataset.py             # Dataset loaders
│   ├── model.py               # ResNet CNN architecture
│   ├── train_model.py         # Training script
│   └── evaluate.py            # Evaluation script
├── backend/                    # FastAPI main backend
│   ├── app/                   # API endpoints, audio processing, prediction logic
│   └── tests/                 # Unit tests
├── chatbot/                    # FastAPI chatbot backend
│   ├── main.py                # Chatbot API endpoints
│   ├── ai_engine.py           # Semantic matching logic
│   ├── database.py            # SQLite setup & schema
│   └── chatbot_logs.db        # SQLite database for storing logs
├── frontend/                   # React + Vite frontend
├── models/                     # Saved model weights
├── run_all.bat                 # Script to launch all 3 services
├── requirements.txt            # All root dependencies
└── README.md                   # This file
```

## 🔧 API Endpoints

### Main Backend (Port 8000)

| Method | Endpoint         | Description                |
| ------ | ---------------- | -------------------------- |
| GET    | `/api/health`    | Health check               |
| POST   | `/api/predict`   | Upload audio for detection |
| GET    | `/docs`          | Swagger API documentation  |

**Example Predict Usage:**
```bash
curl -X POST "http://localhost:8000/api/predict" \
  -F "file=@audio_sample.wav"
```

### Chatbot Backend (Port 8001)

| Method | Endpoint         | Description                                   |
| ------ | ---------------- | --------------------------------------------- |
| POST   | `/ask`           | Send user query & get semantic match response |
| POST   | `/escalate`      | Escalate specific query to human support      |
| GET    | `/log`           | Fetch recent chat logs                        |
| GET    | `/docs`          | Swagger API documentation                     |

## 🧠 Model Details (Deepfake Detection)

- **Architecture**: ResNet-based 2D CNN (4 residual blocks: 32→64→128→256 channels)
- **Input**: Log-Mel spectrogram (80 bands × time frames)
- **Output**: Binary classification (Real vs Fake)
- **Parameters**: ~2.5M trainable parameters
- **Optimizer**: AdamW with cosine annealing LR
- **Anti-overfitting**: Early stopping (patience=7), dropout (0.3), weight decay, data augmentation

## 📄 License

This project uses the ASVspoof 2019 database under the Open Data Commons Attribution License (ODC-By).
