from fastapi import APIRouter

from .train import train_router
from .predict import predict_router
from .update import update_router

def get_spam_routes() -> APIRouter:
    router = APIRouter(prefix="/spam", tags=["spam"])
    router.include_router(train_router)
    router.include_router(predict_router)
    router.include_router(update_router)
    return router