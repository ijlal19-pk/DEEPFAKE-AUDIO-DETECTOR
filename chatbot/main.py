from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session
from typing import List

from ai_engine import engine
from database import get_db, ChatLog

app = FastAPI(title="PFAI Project Chatbot API")

# Setup CORS middleware so the frontend can communicate with it
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify the exact domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    id: int
    response: str
    intent: str
    confidence_score: float

class EscalateRequest(BaseModel):
    id: int

class LogResponse(BaseModel):
    id: int
    user_message: str
    intent: str
    response: str
    confidence_score: float
    escalated: bool
    timestamp: str

@app.post("/ask", response_model=ChatResponse)
async def ask_endpoint(request: ChatRequest, db: Session = Depends(get_db)):
    """
    Endpoint to handle user queries.
    Passes the message to the AI Engine for semantic matching, logs the interaction, and returns the response.
    """
    result = engine.process_query(request.message)
    
    # Log the interaction
    new_log = ChatLog(
        user_message=request.message,
        intent=result["intent"],
        response=result["answer"],
        confidence_score=result["confidence_score"]
    )
    db.add(new_log)
    db.commit()
    db.refresh(new_log)
    
    return ChatResponse(
        id=new_log.id,
        response=result["answer"],
        intent=result["intent"],
        confidence_score=result["confidence_score"]
    )

@app.post("/escalate")
async def escalate_endpoint(request: EscalateRequest, db: Session = Depends(get_db)):
    """
    Endpoint to escalate a specific query to human support.
    """
    log_entry = db.query(ChatLog).filter(ChatLog.id == request.id).first()
    if not log_entry:
        raise HTTPException(status_code=404, detail="Log entry not found")
    
    log_entry.escalated = True
    db.commit()
    
    return {"message": "Query escalated successfully"}

@app.get("/log")
async def get_logs(limit: int = 50, db: Session = Depends(get_db)):
    """
    Endpoint to fetch recent chat logs for review.
    """
    logs = db.query(ChatLog).order_by(ChatLog.timestamp.desc()).limit(limit).all()
    return logs

@app.get("/")
async def root():
    return {"message": "PFAI Project Chatbot API is running"}
