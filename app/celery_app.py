"""Celery application — Redis broker + result backend.

Configured so that a job interrupted by a worker stop/crash is re-queued and
retried (acks_late + reject_on_worker_lost) rather than silently lost.
"""

import threading
import time

from celery import Celery
from celery.signals import worker_process_init

from .config import settings
from .logging_conf import get_logger

logger = get_logger(__name__)

celery_app = Celery(
    "indic_stt",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["app.tasks"],
)

celery_app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,  # one job at a time per worker process
    task_track_started=True,       # expose a STARTED state -> "processing"
    result_expires=settings.result_expires,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
)


def _start_idle_reaper() -> None:
    """Background thread that offloads the model after it has been idle."""
    from . import model

    def _loop() -> None:
        interval = max(5, settings.model_idle_timeout // 2)
        while True:
            time.sleep(interval)
            try:
                if model.offload_if_idle():
                    logger.info("Idle reaper offloaded the model.")
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Idle reaper error: %s", exc)

    t = threading.Thread(target=_loop, name="model-idle-reaper", daemon=True)
    t.start()


@worker_process_init.connect
def _on_worker_init(**_kwargs) -> None:
    """Warm the model only in keep-warm mode; otherwise stay lean until a job."""
    if settings.model_idle_timeout > 0:
        from . import model

        logger.info("Keep-warm mode: pre-loading model at worker start.")
        model.load_model()
        _start_idle_reaper()
