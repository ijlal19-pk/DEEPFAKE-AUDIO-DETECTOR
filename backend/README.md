# Backend - Deepfake Voice Detector API

FastAPI backend for deepfake voice detection inference.

## Setup

```bash
cd backend
pip install -r requirements.txt
```

## Running

```bash
uvicorn app.main:app --reload --port 8000
```

## API Docs

Visit http://localhost:8000/docs for interactive API documentation.

## Endpoints

- `GET /api/health` - Health check
- `POST /api/predict` - Upload audio file for detection

## Testing

```bash
python -m pytest tests/ -v
```
