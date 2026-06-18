from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App configuration, overridable via environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Connection URL for Valkey. `redis://` is just the RESP wire scheme that
    # redis-py uses; it points at our standalone Valkey server.
    valkey_url: str = "redis://localhost:6379"

    # Custom checkpointer knobs (see app/valkey_checkpointer.py).
    checkpoint_ttl_seconds: int = 604800  # 7-day sliding TTL; 0 = never expire
    checkpoint_key_prefix: str = "checkpoint"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:2b"
    temperature: float = 0.7
    app_host: str = "0.0.0.0"
    app_port: int = 8000


settings = Settings()
