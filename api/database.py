"""
SQLite-backed job store (MVP — no PostgreSQL required).
Each job row tracks: id, filename, sha256, status, queued_at, result_path, error.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

from sqlalchemy import Column, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from api.config import DB_PATH


# ──────────────────────────────────────────────────────────────────────────────
# ORM
# ──────────────────────────────────────────────────────────────────────────────
class Base(DeclarativeBase):
    pass


class Job(Base):
    __tablename__ = "jobs"

    id          = Column(String(64),  primary_key=True)
    filename    = Column(String(512), nullable=False)
    sha256      = Column(String(64),  nullable=False)
    status      = Column(String(16),  nullable=False, default="queued")
    queued_at   = Column(String(32),  nullable=False)
    started_at  = Column(String(32),  nullable=True)
    finished_at = Column(String(32),  nullable=True)
    result_path = Column(String(512), nullable=True)   # path to JSON result file
    error       = Column(Text,        nullable=True)


# ──────────────────────────────────────────────────────────────────────────────
# Engine / Session factory
# ──────────────────────────────────────────────────────────────────────────────
_engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
Base.metadata.create_all(_engine)
SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)


def get_session() -> Session:
    return SessionLocal()


# ──────────────────────────────────────────────────────────────────────────────
# CRUD helpers
# ──────────────────────────────────────────────────────────────────────────────
def create_job(job_id: str, filename: str, sha256: str) -> Job:
    now = datetime.datetime.utcnow().isoformat() + "Z"
    with get_session() as s:
        job = Job(id=job_id, filename=filename, sha256=sha256,
                  status="queued", queued_at=now)
        s.add(job)
        s.commit()
        s.refresh(job)
        return job


def get_job(job_id: str) -> Job | None:
    with get_session() as s:
        return s.get(Job, job_id)


def set_running(job_id: str) -> None:
    now = datetime.datetime.utcnow().isoformat() + "Z"
    with get_session() as s:
        job = s.get(Job, job_id)
        if job:
            job.status = "running"
            job.started_at = now
            s.commit()


def set_done(job_id: str, result_path: str) -> None:
    now = datetime.datetime.utcnow().isoformat() + "Z"
    with get_session() as s:
        job = s.get(Job, job_id)
        if job:
            job.status = "done"
            job.finished_at = now
            job.result_path = result_path
            s.commit()


def set_failed(job_id: str, error: str) -> None:
    now = datetime.datetime.utcnow().isoformat() + "Z"
    with get_session() as s:
        job = s.get(Job, job_id)
        if job:
            job.status = "failed"
            job.finished_at = now
            job.error = error[:4000]
            s.commit()


def cleanup_stale_jobs() -> int:
    """Mark any leftover 'running' or orphaned jobs as failed upon startup."""
    with get_session() as s:
        stale = s.query(Job).filter(Job.status == "running").all()
        count = len(stale)
        for j in stale:
            j.status = "failed"
            j.error = "Inference session reset on server restart"
        s.commit()
        return count


def load_result(job_id: str) -> dict | None:
    job = get_job(job_id)
    if job and job.result_path and Path(job.result_path).exists():
        return json.loads(Path(job.result_path).read_text())
    return None
