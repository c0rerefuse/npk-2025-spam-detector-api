from fastapi import APIRouter

from .v1 import get_v1_routes

def get_api_routes() -> APIRouter:
    router = APIRouter(prefix="/api")
    router.include_router(get_v1_routes())
    return router