"""Celery task implementing the transcription pipeline.

download (S3 proxy) -> ffmpeg 16kHz mono WAV -> NeMo transcribe.
Temp files are always cleaned up; the model is offloaded from RAM per policy.
"""

from typing import Optional

from . import audio, model
from .celery_app import celery_app
from .logging_conf import get_logger

logger = get_logger(__name__)


@celery_app.task(name="app.tasks.transcribe_audio", bind=True)
def transcribe_audio(self, url: str, language: Optional[str] = None) -> dict:
    webm_path = None
    wav_path = None
    filename = url.split("/")[-1]
    try:
        webm_path = audio.download_audio(url)
        wav_path = audio.convert_to_wav(webm_path)
        logger.info("Transcribing %s", filename)
        transcript = model.transcribe(wav_path)
        logger.info("Done: %s -> %d chars", filename, len(transcript))
        return {"transcript": transcript, "filename": filename}
    finally:
        audio.cleanup(*(p for p in (webm_path, wav_path) if p is not None))
        # Free ~2.5GB of RAM once the job is done (per configured policy).
        model.maybe_offload()
