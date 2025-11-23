from fastapi import APIRouter
from fastapi.responses import StreamingResponse
import json

from models.spam_detector import SpamDetector

train_router = APIRouter(prefix="/train")

def train_model_stream():
    detector = SpamDetector()
    
    yield json.dumps({"status": "started", "message": "Обучение модели началось"}) + "\n"
    
    try:
        metrics = detector.train()
        yield json.dumps({"status": "training", "message": "Модель успешно обучена"}) + "\n"
        yield json.dumps({"status": "saving", "message": "Сохранение модели..."}) + "\n"
        
        detector.save_model("spam_model.pkl")
        
        yield json.dumps({
            "status": "completed", 
            "message": "Обучение завершено",
            "accuracy": metrics['accuracy']
        }) + "\n"
        
    except Exception as e:
        yield json.dumps({"status": "error", "message": f"Ошибка: {str(e)}"}) + "\n"

@train_router.post("")
async def train_model():
    return StreamingResponse(
        train_model_stream(),
        media_type="application/x-ndjson"
    )

