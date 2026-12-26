"""
Pydantic request / response schemas for the Phase 6 API.
"""
from __future__ import annotations

import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ──────────────────────────────────────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────────────────────────────────────
class JobStatus(str, Enum):
    queued  = "queued"
    running = "running"
    done    = "done"
    failed  = "failed"


# ──────────────────────────────────────────────────────────────────────────────
# Sub-schemas
# ──────────────────────────────────────────────────────────────────────────────
class SuspiciousSegment(BaseModel):
    start_s:     float
    end_s:       float
    mean_prob:   float
    peak_prob:   float
    peak_time_s: float


class FullFaceScores(BaseModel):
    mean_prob:   float
    median_prob: float
    top30_prob:  float
    max_prob:    float
    n_samples:   int
    n_face:      int
    flagged_segments: list[SuspiciousSegment] = []
    temporal_method:  str = "unknown"


class MouthScores(BaseModel):
    mean_prob:   float
    median_prob: float
    top30_prob:  float
    max_prob:    float
    n_samples:   int
    n_face:      int
    flagged_segments: list[SuspiciousSegment] = []
    temporal_method:  str = "unknown"


class AVScores(BaseModel):
    ned:       float | None = None
    wer:       float | None = None
    cer:       float | None = None
    lip_text:  str = ""
    audio_text: str = ""
    available: bool = False
    error:     str | None = None


class ChainOfCustody(BaseModel):
    sha256:           str
    received_at:      str         # ISO-8601
    inference_start:  str | None = None
    inference_end:    str | None = None
    fullface_ckpt_sha256: str | None = None
    mouth_ckpt_sha256:    str | None = None
    api_version:      str
    model_versions: dict[str, str] = {}


class ForensicResult(BaseModel):
    job_id:      str
    filename:    str
    status:      JobStatus
    verdict:     str | None = None     # "FAKE" | "REAL" | "UNCERTAIN"
    confidence:  float | None = None   # fused probability of fake
    fused_score: float | None = None   # same as confidence (alias)

    fullface:    FullFaceScores | None = None
    mouth:       MouthScores    | None = None
    av:          AVScores       | None = None

    n_gradcam_frames: int = 0
    flagged_segments: list[SuspiciousSegment] = []
    bilstm_active:    bool = False

    chain_of_custody: ChainOfCustody | None = None
    error:            str | None = None
    created_at:       str = Field(default_factory=lambda: datetime.datetime.utcnow().isoformat() + "Z")


# ──────────────────────────────────────────────────────────────────────────────
# Job status / upload response
# ──────────────────────────────────────────────────────────────────────────────
class UploadResponse(BaseModel):
    job_id:   str
    filename: str
    sha256:   str
    status:   JobStatus = JobStatus.queued
    message:  str = "Job queued. Poll /status/{job_id} for progress."


class StatusResponse(BaseModel):
    job_id:    str
    status:    JobStatus
    filename:  str | None = None
    queued_at: str | None = None
    message:   str | None = None


class HealthResponse(BaseModel):
    status:      str
    gpu:         str
    api_version: str
    models: dict[str, Any] = {}
    timestamp:   str = Field(default_factory=lambda: datetime.datetime.utcnow().isoformat() + "Z")
