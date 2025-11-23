from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List

from models.spam_detector import SpamDetector

predict_router = APIRouter(prefix="/predict")

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    is_spam: bool
    spam_chance: float

class BatchPredictRequest(BaseModel):
    texts: List[str]

class BatchPredictResponse(BaseModel):
    predictions: List[dict]

@predict_router.post("", response_model=PredictResponse)
async def predict_spam(request: PredictRequest):
    detector = SpamDetector()
    try:
        detector.load_model("spam_model.pkl")
    except:
        raise HTTPException(status_code=400, detail="Модель не обучена. Сначала выполните обучение.")
    
    result = detector.predict(request.text)
    return PredictResponse(
        is_spam=result['is_spam'],
        spam_chance=result['spam_chance']
    )

@predict_router.post("/batch", response_model=BatchPredictResponse)
async def predict_spam_batch(request: BatchPredictRequest):
    detector = SpamDetector()
    try:
        detector.load_model("spam_model.pkl")
    except:
        raise HTTPException(status_code=400, detail="Модель не обучена. Сначала выполните обучение.")
    
    predictions = []
    for text in request.texts:
        result = detector.predict(text)
        predictions.append({
            "text": text,
            "is_spam": result['is_spam'],
            "spam_chance": result['spam_chance']
        })
    
    return BatchPredictResponse(predictions=predictions)