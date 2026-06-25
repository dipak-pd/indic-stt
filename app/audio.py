"""Audio acquisition + conversion — ported from the Colab notebook helpers.

download_audio(): fetch the .webm via the S3 download proxy.
convert_to_wav(): ffmpeg -> 16kHz mono 16-bit PCM WAV (required by NeMo Conformer).

Each call uses a unique filename (uuid4) so concurrent jobs never collide.
"""

import os
import subprocess
import uuid
from pathlib import Path

import requests

from .config import settings
from .logging_conf import get_logger

logger = get_logger(__name__)


def _tmp_dir() -> Path:
    d = Path(settings.tmp_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d


def download_audio(s3_url: str) -> Path:
    """Download audio via the S3 proxy API. Returns the local .webm path."""
    headers = {"Content-Type": "application/json"}
    if settings.download_auth_header:
        headers["Authorization"] = settings.download_auth_header

    logger.info("Downloading audio via proxy: %s", s3_url)
    response = requests.post(
        settings.download_api,
        headers=headers,
        json={"path": s3_url},
        timeout=settings.download_timeout,
    )
    response.raise_for_status()

    webm_path = _tmp_dir() / f"audio_{uuid.uuid4().hex}.webm"
    webm_path.write_bytes(response.content)

    size_kb = webm_path.stat().st_size / 1024
    logger.info("Saved %.1f KB -> %s", size_kb, webm_path)
    return webm_path


def convert_to_wav(webm_path: Path) -> Path:
    """Convert a .webm file to 16kHz mono 16-bit PCM WAV via ffmpeg."""
    wav_path = webm_path.with_suffix(".wav")
    logger.info("Converting to 16kHz mono WAV: %s", wav_path)
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(webm_path),
            "-ar", "16000",          # 16kHz sample rate
            "-ac", "1",              # mono
            "-acodec", "pcm_s16le",  # 16-bit PCM
            str(wav_path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()}")
    return wav_path


def cleanup(*paths: Path) -> None:
    """Best-effort removal of temporary files."""
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.remove(p)
        except OSError as exc:  # pragma: no cover - best effort
            logger.warning("Failed to remove temp file %s: %s", p, exc)
