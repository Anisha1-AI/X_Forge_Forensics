"""
File storage utilities: save uploads, compute SHA-256, manage result directories.
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import aiofiles

from api.config import RESULT_DIR, UPLOAD_DIR, MAX_UPLOAD_MB


# ──────────────────────────────────────────────────────────────────────────────
# SHA-256
# ──────────────────────────────────────────────────────────────────────────────
def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_of_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ──────────────────────────────────────────────────────────────────────────────
# Upload
# ──────────────────────────────────────────────────────────────────────────────
async def save_upload(job_id: str, filename: str, data: bytes) -> Path:
    """Write the raw upload bytes to UPLOAD_DIR/<job_id>/<filename>."""
    dest_dir = UPLOAD_DIR / job_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    async with aiofiles.open(dest, "wb") as f:
        await f.write(data)
    return dest


# ──────────────────────────────────────────────────────────────────────────────
# Result directory
# ──────────────────────────────────────────────────────────────────────────────
def result_dir(job_id: str) -> Path:
    d = RESULT_DIR / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def result_json_path(job_id: str) -> Path:
    return result_dir(job_id) / "result.json"


def gradcam_dir(job_id: str) -> Path:
    d = result_dir(job_id) / "gradcam"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ──────────────────────────────────────────────────────────────────────────────
# Cleanup
# ──────────────────────────────────────────────────────────────────────────────
def delete_upload(job_id: str) -> None:
    p = UPLOAD_DIR / job_id
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)
