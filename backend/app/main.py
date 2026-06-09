"""
FastAPI application for Deepfake Voice Detection.
Provides REST API endpoints for audio file analysis.
"""

import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.predict import get_predictor
from app.config import MAX_FILE_SIZE, ALLOWED_EXTENSIONS

app = FastAPI(
    title="Deepfake Voice Detector API",
    description="API for detecting AI-generated (deepfake) voices using deep learning",
    version="1.0.0"
)

# CORS middleware for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    print("Loading deepfake voice detection model...")
    get_predictor()
    print("Model ready!")


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": get_predictor().model is not None,
        "service": "Deepfake Voice Detector API"
    }


@app.post("/api/predict")
async def predict_audio(file: UploadFile = File(...)):
    """
    Analyze an audio file for deepfake detection.

    Accepts: WAV, FLAC, MP3, OGG, M4A, WMA, AAC
    Returns: Prediction with confidence score
    """
    # Validate file extension
    file_ext = os.path.splitext(file.filename or "")[1].lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{file_ext}'. "
                   f"Supported: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # Read file
    try:
        audio_bytes = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading file: {str(e)}")

    # Check file size
    if len(audio_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {MAX_FILE_SIZE // (1024*1024)}MB"
        )

    if len(audio_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    # Run prediction
    try:
        predictor = get_predictor()
        result = predictor.predict(audio_bytes)
        return JSONResponse(content={
            "success": True,
            "filename": file.filename,
            "prediction": result
        })
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Deepfake Voice Detector API",
        "docs": "/docs",
        "health": "/api/health",
        "predict": "POST /api/predict"
    }
