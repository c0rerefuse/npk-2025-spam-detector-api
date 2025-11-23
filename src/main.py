from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from api import get_api_routes
from models.spam_detector import SpamDetector

class Application:
    def __init__(self) -> None:
        self.app = FastAPI(lifespan=self.lifespan)
        self.spam_detector = SpamDetector()

    @asynccontextmanager
    async def lifespan(self, app: FastAPI):
        try:
            self.spam_detector.load_model("spam_model.pkl")
            print("✅ Модель загружена успешно")
        except:
            print("⚠️  Модель не найдена, требуется обучение")
        
        app.include_router(get_api_routes())
        yield
 
    def start(self) -> None:
        uvicorn.run(self.app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    Application().start()