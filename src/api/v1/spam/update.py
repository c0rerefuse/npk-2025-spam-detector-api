from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List

from models.spam_detector import SpamDetector

update_router = APIRouter(prefix="/update")

class UpdateRequest(BaseModel):
    texts: List[str]
    labels: List[int]

class UpdateResponse(BaseModel):
    message: str

@update_router.post("", response_model=UpdateResponse)
async def update_model(request: UpdateRequest):
    if len(request.texts) != len(request.labels):
        raise HTTPException(status_code=400, detail="Количество текстов и меток должно совпадать")
    
    detector = SpamDetector()
    try:
        detector.load_model("spam_model.pkl")
    except:
        raise HTTPException(status_code=400, detail="Модель не обучена. Сначала выполните обучение.")
    
    detector.update(request.texts, request.labels)
    detector.save_model("spam_model.pkl")
    
    return UpdateResponse(message="Модель успешно обновлена")