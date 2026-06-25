"""FastAPI application.

Stateless: enqueues Celery jobs and reads their results from Redis. It never
loads the model, so the API container stays small and scales independently.
"""

from celery.result import AsyncResult
from fastapi import FastAPI

from .celery_app import celery_app
from .logging_conf import get_logger
from .schemas import (
    HealthResponse,
    JobResultResponse,
    JobStatus,
    TranscribeRequest,
    TranscribeResponse,
)
from .tasks import transcribe_audio

logger = get_logger(__name__)

app = FastAPI(title="Indic STT API", version="0.1.0")

# Celery state -> public status mapping.
_STATE_MAP = {
    "PENDING": JobStatus.queued,
    "RECEIVED": JobStatus.queued,
    "STARTED": JobStatus.processing,
    "RETRY": JobStatus.processing,
    "SUCCESS": JobStatus.done,
    "FAILURE": JobStatus.error,
    "REVOKED": JobStatus.error,
}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.post("/transcribe", response_model=TranscribeResponse, status_code=202)
def transcribe(req: TranscribeRequest) -> TranscribeResponse:
    task = transcribe_audio.delay(req.url, req.language)
    logger.info("Enqueued job %s for %s", task.id, req.url)
    return TranscribeResponse(job_id=task.id, status=JobStatus.queued)


@app.get("/jobs/{job_id}", response_model=JobResultResponse)
def job_status(job_id: str) -> JobResultResponse:
    result: AsyncResult = celery_app.AsyncResult(job_id)
    status = _STATE_MAP.get(result.state, JobStatus.processing)

    if status is JobStatus.done:
        payload = result.result or {}
        return JobResultResponse(
            job_id=job_id,
            status=status,
            transcript=payload.get("transcript"),
            filename=payload.get("filename"),
        )
    if status is JobStatus.error:
        return JobResultResponse(
            job_id=job_id,
            status=status,
            error=str(result.result),
        )
    return JobResultResponse(job_id=job_id, status=status)
