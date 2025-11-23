from fastapi import APIRouter

from .spam import get_spam_routes

def get_v1_routes() -> APIRouter:
    router = APIRouter(prefix="/v1")
    router.include_router(get_spam_routes())
    return router