from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    app_name: str = "Spam Detector API"
    
    class Config:
        env_file = ".env"