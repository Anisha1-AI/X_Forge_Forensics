"""
Background job runner for Phase 6.

Strategy (Windows-friendly MVP):
  - Try Celery + Redis first. If Redis is not running, fall back to a
    ThreadPoolExecutor with a single worker (serialises GPU work).
  - Either way the public API is the same: submit_job(job_id, video_path, sha256)

Celery tasks are defined here; the FastAPI app imports submit_job() only.
"""
from __future__ import annotations

import concurrent.futures
import json
import traceback
from pathlib import Path

# ── attempt Redis/Celery ──────────────────────────────────────────────────────
_USE_CELERY = False
try:
    import redis as _redis_mod
    _rc = _redis_mod.Redis.from_url("redis://localhost:6379/0", socket_connect_timeout=1)
    _rc.ping()
    _USE_CELERY = True
    print("[tasks] Redis is reachable — using Celery backend.")
except Exception as _e:
    print(f"[tasks] Redis unavailable ({_e}). Falling back to ThreadPoolExecutor.")

if _USE_CELERY:
    from celery import Celery
    from api.config import REDIS_URL
    celery_app = Celery("forensic", broker=REDIS_URL, backend=REDIS_URL)
    celery_app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        task_acks_late=True,
        worker_prefetch_multiplier=1,   # one GPU job at a time
    )
else:
    celery_app = None

# ── thread fallback (parallel workers) ──────────────────────────
_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=2)


# ──────────────────────────────────────────────────────────────────────────────
# The actual work function (used by both Celery and thread fallback)
# ──────────────────────────────────────────────────────────────────────────────
def _run_job(job_id: str, video_path_str: str, sha256: str) -> None:
    """Called in a worker thread or Celery worker process."""
    # Import here so heavy models are not loaded in the API process
    # when using Celery (they are loaded in the worker process instead).
    from api import database as db
    from api import storage
    from api.inference import run_inference

    db.set_running(job_id)
    try:
        result = run_inference(Path(video_path_str), job_id, sha256)
        rpath  = storage.result_json_path(job_id)
        rpath.write_text(json.dumps(result, indent=2))
        db.set_done(job_id, str(rpath))
    except Exception:
        err = traceback.format_exc()
        db.set_failed(job_id, err)


# ──────────────────────────────────────────────────────────────────────────────
# Celery task (only registered when Celery is available)
# ──────────────────────────────────────────────────────────────────────────────
if _USE_CELERY:
    @celery_app.task(name="tasks.run_job", bind=True, max_retries=0)
    def celery_run_job(self, job_id: str, video_path_str: str, sha256: str) -> None:
        _run_job(job_id, video_path_str, sha256)


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────
def submit_job(job_id: str, video_path: Path, sha256: str) -> None:
    """Queue the inference job. Works with or without Redis/Celery."""
    if _USE_CELERY:
        celery_run_job.delay(job_id, str(video_path), sha256)
    else:
        _EXECUTOR.submit(_run_job, job_id, str(video_path), sha256)
