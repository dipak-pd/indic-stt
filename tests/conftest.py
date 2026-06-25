"""Test setup: force Celery into eager mode so nothing touches a real broker."""

import os

# Must be set before app modules read settings / build the Celery app.
os.environ.setdefault("REDIS_URL", "memory://")
os.environ.setdefault("TMP_DIR", "/tmp/indic_stt_tests")

from app.celery_app import celery_app  # noqa: E402

celery_app.conf.task_always_eager = True
celery_app.conf.task_eager_propagates = True
