"""Configuración de la aplicación."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Lee el entorno y, opcionalmente, un archivo .env local."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "SmartSupport AI"
    database_url: str = "sqlite:///./smartsupport.db"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    fastembed_cache_dir: str | None = None
    fastembed_local_files_only: bool = False
    confidence_threshold: float = Field(default=0.55, ge=0, le=1)
    # Coseno provisional para suggested_action, independiente de la confianza calibrada.
    similarity_threshold: float = Field(default=0.55, ge=-1, le=1)
    max_ticket_text_length: int = Field(default=2000, gt=0)
    classifier_model_path: Path = Path("models/classifier.joblib")
    random_seed: int = 42
