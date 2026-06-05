from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    region: str = "Demo Coastal City"
    api_token: str = "demo-token"
    use_neo4j: bool = False
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "climate-resilience"
    llm_provider: str = "ollama"
    groq_api_key: str | None = None
    groq_model: str = "llama-3.1-8b-instant"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    data_dir: Path = Path(__file__).parent / "data" / "sample"

    model_config = SettingsConfigDict(env_prefix="CRO_", env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
