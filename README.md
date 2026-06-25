# indic_stt — Scalable CPU Speech-to-Text API

A production-style service version of the AI4Bharat Indic Conformer transcription
notebook. Pass an audio URL → get speech-to-text back. Runs on **Ubuntu, CPU-only**.

- **Model:** `ai4bharat/indic-conformer-600m-multilingual` (Hindi, English, 20+ Indian languages)
- **Pipeline (unchanged from the notebook):** download via the S3 proxy API →
  `ffmpeg` to 16kHz mono WAV → NeMo transcribe.
- **Design:** async job queue. A light stateless **API** enqueues jobs into
  **Redis**; a pool of **Celery workers** processes them.

## Architecture

```
client ──POST /transcribe {url}──▶ API (FastAPI) ──enqueue──▶ Redis ──▶ worker(s)
client ──GET  /jobs/{id} ────────▶ API ──read result─────────┘   download→ffmpeg→transcribe
```

- **api** — FastAPI/uvicorn. Stateless, never loads the model. Scales freely.
- **worker** — Celery, `concurrency=1`. Loads the model into RAM **only while a
  job runs**, then offloads it. Scale by replica count.
- **redis** — broker + result store (AOF-persisted so jobs survive a restart).

### Model memory lifecycle
- **Disk cache (download once):** weights (~2.3GB) live in the `hf_cache` volume.
  Downloaded on the very first job, reused forever after — never re-downloaded,
  even across restarts.
- **RAM (offload after job):** the worker holds the model in memory only during a
  job (~2.5GB), then frees it. Controlled by `OFFLOAD_AFTER_JOB` (default `true`).
  Set `MODEL_IDLE_TIMEOUT > 0` to keep it warm under sustained load and offload
  only after N idle seconds.

## Quick start (Docker)

```bash
cp .env.example .env          # adjust if needed
docker compose build
docker compose up -d
docker compose ps             # redis / api / worker should be healthy
```

Health check:

```bash
curl localhost:8000/health    # {"status":"ok"}
```

Submit a job and poll for the result:

```bash
JOB=$(curl -s -XPOST localhost:8000/transcribe \
  -H 'content-type: application/json' \
  -d '{"url":"https://multiply-support-tickets.s3.ap-south-1.amazonaws.com/PROD/voice/0c1af655-2a7d-4044-a3f6-0b49d22a0a6c/TKT-2025-0009_1764608351293_7664084589ac97fc.webm"}' \
  | jq -r .job_id)

# Poll until status is "done" (first ever job also downloads the ~2.3GB model).
curl -s localhost:8000/jobs/$JOB | jq
```

Example responses:

```jsonc
// POST /transcribe  -> 202
{ "job_id": "a1b2c3...", "status": "queued" }

// GET /jobs/{id}
{ "job_id": "a1b2c3...", "status": "processing" }
{ "job_id": "a1b2c3...", "status": "done", "transcript": "...", "filename": "TKT-...webm" }
{ "job_id": "a1b2c3...", "status": "error", "error": "ffmpeg failed: ..." }
```

## Scaling

Throughput scales horizontally by adding worker containers:

```bash
docker compose up -d --scale worker=4
```

Each worker holds **one** model instance while busy. **Size the host for
~2.5GB RAM per concurrently-busy worker** (plus model load headroom). The API and
Redis are shared and cheap.

## Process start/stop behavior

- **Worker idle:** model not in RAM (low memory).
- **Worker stops mid-job:** the job is re-queued and retried on another worker
  (`task_acks_late` + `task_reject_on_worker_lost`) — not lost.
- **Downtime:** queued jobs persist in Redis (AOF); the disk model cache persists
  in its volume, so restarted workers load from cache and never re-download.
- **API stops:** in-flight jobs already in Redis are unaffected.

## Configuration

All settings are environment variables (see `.env.example`). Key ones:

| Variable | Default | Purpose |
|---|---|---|
| `DOWNLOAD_API` | shield-prod… | S3 download proxy endpoint |
| `DOWNLOAD_AUTH_HEADER` | _(empty)_ | Optional `Authorization` header for the proxy |
| `MODEL_NAME` | ai4bharat/indic-conformer-600m-multilingual | Model id |
| `HF_TOKEN` | _(empty)_ | HF login token (only if the repo is gated) |
| `OFFLOAD_AFTER_JOB` | `true` | Free model RAM after each job |
| `MODEL_IDLE_TIMEOUT` | `0` | Keep-warm seconds (0 = offload immediately) |
| `TORCH_NUM_THREADS` | #CPUs | Inference thread count |
| `REDIS_URL` | redis://redis:6379/0 | Broker + result backend |

## Local development (without Docker)

Requires Python 3.10, `ffmpeg`, and a running Redis.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# terminal 1
celery -A app.celery_app worker --concurrency=1 -l info
# terminal 2
uvicorn app.main:app --reload
```

## Tests

```bash
pytest
```

`test_audio.py` exercises the ffmpeg conversion on a generated tone (skips if
`ffmpeg` is absent). `test_api.py` runs Celery in eager mode with the model
mocked, so no 2.3GB download is needed.
