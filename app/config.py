"""Environment-driven configuration.

Every value can be overridden via an environment variable (or a .env file).
See .env.example for the full list.
"""

import os

from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_threads() -> int:
    return os.cpu_count() or 1


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Download proxy (same behavior as the notebook) ---
    download_api: str = "https://shield-prod.letsmultiply.app/v1/api/s3/file/download"
    # Optional auth header value, e.g. "Bearer xxx". Sent only if non-empty.
    download_auth_header: str = ""
    download_timeout: int = 60  # seconds

    # --- Model ---
    model_name: str = "ai4bharat/indic-conformer-600m-multilingual"
    hf_token: str = ""  # only needed if the HF repo is gated
    # Directory where model weights are cached on disk (mounted volume in Docker).
    hf_home: str = "/cache/huggingface"

    # --- Memory lifecycle ---
    # Offload the model from RAM after each job (frees ~2.5GB while idle).
    offload_after_job: bool = True
    # If > 0, keep the model warm and only offload after this many idle seconds.
    # When 0 (default), offload immediately after each job per request.
    model_idle_timeout: int = 0

    # --- Compute ---
    torch_num_threads: int = _default_threads()

    # --- Queue / broker ---
    redis_url: str = "redis://redis:6379/0"
    result_expires: int = 86400  # seconds to retain job results in Redis

    # --- Filesystem ---
    tmp_dir: str = "/tmp/voice_tickets"


settings = Settings()
