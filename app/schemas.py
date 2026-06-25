"""Pydantic request/response models for the API."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class TranscribeRequest(BaseModel):
    url: str = Field(..., description="Audio URL passed to the S3 download proxy.")
    language: Optional[str] = Field(
        None,
        description="Optional language hint. The model auto-detects when omitted.",
    )


class JobStatus(str, Enum):
    queued = "queued"
    processing = "processing"
    done = "done"
    error = "error"


class TranscribeResponse(BaseModel):
    job_id: str
    status: JobStatus


class JobResultResponse(BaseModel):
    job_id: str
    status: JobStatus
    transcript: Optional[str] = None
    filename: Optional[str] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str = "ok"
