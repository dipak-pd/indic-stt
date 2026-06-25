# NeMo ASR is well-supported on Python 3.10 (not the host's 3.13).
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    HF_HUB_CACHE=/cache/huggingface/hub

# System deps: ffmpeg for audio conversion, libsndfile for soundfile/NeMo.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps with the CPU torch wheel index.
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
       --extra-index-url https://download.pytorch.org/whl/cpu

COPY app ./app

# Persistent model cache lives here (mounted volume in compose).
RUN mkdir -p /cache/huggingface

EXPOSE 8000

# Default command runs the API; the worker service overrides it in compose.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
