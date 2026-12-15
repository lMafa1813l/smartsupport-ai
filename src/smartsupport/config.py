"""Configuración de la aplicación."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Lee el entorno y, opcionalmente, un archivo .env local."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "SmartSupport AI"
    database_url: str = "sqlite:///./smartsupport.db"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    confidence_threshold: float = Field(default=0.60, ge=0, le=1)
    random_seed: int = 42
