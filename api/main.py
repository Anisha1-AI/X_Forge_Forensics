"""
Phase 6 – FastAPI application.

Endpoints
─────────
POST  /upload                  Upload a video file; returns job_id
GET   /status/{job_id}         Poll job state (queued / running / done / failed)
GET   /result/{job_id}         Full ForensicResult JSON
GET   /heatmap/{job_id}/{name} Stream a Grad-CAM JPEG by filename
GET   /heatmaps/{job_id}       List all Grad-CAM frame names for a job
GET   /health                  Model versions, GPU info, API version
"""
from __future__ import annotations

import datetime
import uuid
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

import api.config as CFG
from fastapi.staticfiles import StaticFiles
from api import database as db
from api.models import (
    ForensicResult, HealthResponse, JobStatus,
    StatusResponse, UploadResponse,
)
from api.storage import gradcam_dir, save_upload, sha256_of_bytes
from api.tasks import submit_job

# ──────────────────────────────────────────────────────────────────────────────
# App
# ──────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Forensic Media Authentication API",
    description=(
        "Multimodal deepfake detection: full-face EfficientNet-B0 + mouth specialist "
        "+ audio-visual NED branch. Phase 6 backend."
    ),
    version=CFG.API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────────────────────────────────────
# Startup: load models into the API process (no Celery → thread fallback)
# ──────────────────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def _startup() -> None:
    # Importing api.inference triggers model loading (singleton pattern).
    # If using Celery the API process does NOT need the models itself;
    # but in the thread-fallback mode models are loaded once here.
    print("[main] API startup — cleaning stale jobs & pre-loading inference models …")
    db.cleanup_stale_jobs()
    import api.inference  # noqa: F401  (side-effect: loads all models)
    print("[main] API ready.")


# ──────────────────────────────────────────────────────────────────────────────
# /health
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    from api.inference import model_info
    gpu_info = (
        f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory // 1024**3} GB)"
        if torch.cuda.is_available() else "CPU only"
    )
    return HealthResponse(
        status="ok",
        gpu=gpu_info,
        api_version=CFG.API_VERSION,
        models=model_info(),
    )


# ──────────────────────────────────────────────────────────────────────────────
# POST /upload
# ──────────────────────────────────────────────────────────────────────────────
@app.post("/upload", response_model=UploadResponse, status_code=202, tags=["inference"])
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    """
    Upload a video file (mp4 / avi / mov / mkv).
    Returns a *job_id* to poll with GET /status/{job_id}.
    """
    # ── validate ──────────────────────────────────────────────────────────────
    allowed_ext = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed_ext:
        raise HTTPException(422, f"Unsupported file type '{suffix}'. Allowed: {allowed_ext}")

    data = await file.read()
    size_mb = len(data) / 1024 / 1024
    if size_mb > CFG.MAX_UPLOAD_MB:
        raise HTTPException(413, f"File too large ({size_mb:.1f} MB > {CFG.MAX_UPLOAD_MB} MB limit).")

    # ── store & hash ──────────────────────────────────────────────────────────
    job_id = str(uuid.uuid4())
    sha256 = sha256_of_bytes(data)
    safe_name = Path(file.filename).name  # strip path components
    video_path = await save_upload(job_id, safe_name, data)

    # ── job record ────────────────────────────────────────────────────────────
    db.create_job(job_id, safe_name, sha256)

    # ── queue ─────────────────────────────────────────────────────────────────
    submit_job(job_id, video_path, sha256)

    return UploadResponse(job_id=job_id, filename=safe_name, sha256=sha256)


# ──────────────────────────────────────────────────────────────────────────────
# GET /status/{job_id}
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/status/{job_id}", response_model=StatusResponse, tags=["inference"])
async def status(job_id: str) -> StatusResponse:
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, f"Job '{job_id}' not found.")
    return StatusResponse(
        job_id=job_id,
        status=JobStatus(job.status),
        filename=job.filename,
        queued_at=job.queued_at,
        message=(job.error[:200] if job.status == "failed" else None),
    )


# ──────────────────────────────────────────────────────────────────────────────
# GET /result/{job_id}
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/result/{job_id}", response_model=ForensicResult, tags=["inference"])
async def result(job_id: str) -> JSONResponse:
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, f"Job '{job_id}' not found.")
    if job.status == "queued":
        raise HTTPException(202, "Job is still queued.")
    if job.status == "running":
        raise HTTPException(202, "Job is still running.")
    if job.status == "failed":
        raise HTTPException(500, f"Job failed: {job.error}")

    data = db.load_result(job_id)
    if data is None:
        raise HTTPException(500, "Result file missing — internal error.")
    return JSONResponse(content=data)


# ──────────────────────────────────────────────────────────────────────────────
# GET /report/{job_id}  — download PDF or HTML report (Phase 7 RAG)
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/report/{job_id}", tags=["reporting"])
async def get_report(job_id: str, format: str = "pdf"):
    """Download forensic report in PDF or HTML format."""
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, f"Job '{job_id}' not found.")
    if job.status != "done":
        raise HTTPException(400, f"Job is in state '{job.status}', report not ready.")

    data = db.load_result(job_id)
    if not data:
        raise HTTPException(500, "Result data not found.")

    from rag.report_generator import generate_html_report, generate_pdf_report
    rdir = Path(CFG.RESULT_DIR) / job_id
    fmt = format.lower().strip()

    if fmt == "html":
        report_path = rdir / "report.html"
        generate_html_report(data, report_path)
        return FileResponse(str(report_path), media_type="text/html", filename=f"forensic_report_{job_id}.html")
    else:
        report_path = rdir / "report.pdf"
        gdir = gradcam_dir(job_id)
        g_imgs = sorted(list(gdir.glob("*.jpg")))
        generate_pdf_report(data, report_path, gradcam_images=g_imgs)
        return FileResponse(str(report_path), media_type="application/pdf", filename=f"forensic_report_{job_id}.pdf")


# ──────────────────────────────────────────────────────────────────────────────
# RAG & LLM Modular API Endpoints
# ──────────────────────────────────────────────────────────────────────────────
from pydantic import BaseModel

class RagQueryRequest(BaseModel):
    query: str
    top_k: int = 4

class ReportGenerateRequest(BaseModel):
    job_id: str

@app.post("/api/rag/query", tags=["rag"])
async def rag_query(req: RagQueryRequest) -> dict:
    """Execute vector query across the forensic knowledge base."""
    from rag.retriever import SimpleForensicRetriever
    retriever = SimpleForensicRetriever()
    results = retriever.retrieve(req.query, top_k=req.top_k)
    return {"query": req.query, "count": len(results), "results": results}


@app.post("/api/rag/index", tags=["rag"])
async def rag_index() -> dict:
    """Rebuild the vector index across all forensic knowledge documents."""
    from rag.retriever import get_vector_db
    vdb = get_vector_db()
    count = vdb.index()
    return {"status": "ok", "indexed_chunks": count}


@app.get("/api/rag/pdf", tags=["rag"])
async def get_rag_pdf() -> FileResponse:
    """Download the complete compiled RAG Knowledge Base and Forensic Standards PDF."""
    pdf_path = CFG.PROJECT_ROOT / "reports" / "X_Forge_Forensics_RAG_Knowledge_Base.pdf"
    if not pdf_path.exists():
        import generate_rag_pdf
        generate_rag_pdf.build_pdf()
    return FileResponse(
        str(pdf_path),
        media_type="application/pdf",
        filename="X_Forge_Forensics_RAG_Knowledge_Base.pdf"
    )


@app.get("/api/metrics/pdf", tags=["reporting"])
async def get_metrics_pdf() -> FileResponse:
    """Download the comprehensive Research Paper Evaluation Metrics Guide PDF."""
    pdf_path = CFG.PROJECT_ROOT / "reports" / "Research_Paper_Forensic_Metrics_Guide.pdf"
    if not pdf_path.exists():
        import generate_metrics_pdf
        generate_metrics_pdf.build_pdf()
    return FileResponse(
        str(pdf_path),
        media_type="application/pdf",
        filename="Research_Paper_Forensic_Metrics_Guide.pdf"
    )


@app.get("/api/plots/pdf", tags=["reporting"])
async def get_plots_pdf() -> FileResponse:
    """Download the scientific Research Paper Benchmark Plots & Visualizations PDF."""
    pdf_path = CFG.PROJECT_ROOT / "reports" / "Research_Paper_Metric_Plots.pdf"
    if not pdf_path.exists():
        import generate_plots_and_pdf
        generate_plots_and_pdf.compile_plots_pdf()
    return FileResponse(
        str(pdf_path),
        media_type="application/pdf",
        filename="Research_Paper_Metric_Plots.pdf"
    )


@app.post("/api/report/generate", tags=["reporting"])
async def api_generate_report(req: ReportGenerateRequest) -> JSONResponse:
    """Trigger generation of structured grounded report for a completed analysis."""
    job = db.get_job(req.job_id)
    if job is None:
        raise HTTPException(404, f"Job '{req.job_id}' not found.")
    if job.status != "done":
        raise HTTPException(400, f"Job is in state '{job.status}', report not ready.")

    data = db.load_result(req.job_id)
    if not data:
        raise HTTPException(500, "Result data not found.")

    from rag.report_engine import generate_structured_report
    report = generate_structured_report(data, case_id=req.job_id)
    rdir = Path(CFG.RESULT_DIR) / req.job_id
    rdir.mkdir(parents=True, exist_ok=True)
    report_file = rdir / "report_structured.json"
    import json
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return JSONResponse(content=report)


@app.get("/api/report/{case_id}", tags=["reporting"])
async def api_get_report(case_id: str) -> JSONResponse:
    """Fetch the structured report JSON for a case / job."""
    rdir = Path(CFG.RESULT_DIR) / case_id
    report_file = rdir / "report_structured.json"
    if report_file.exists():
        import json
        return JSONResponse(content=json.loads(report_file.read_text(encoding="utf-8")))

    # On-demand fallback generation
    job = db.get_job(case_id)
    if job is None:
        raise HTTPException(404, f"Case/Job '{case_id}' not found.")
    data = db.load_result(case_id)
    if not data:
        raise HTTPException(404, f"Result data for '{case_id}' not found.")

    from rag.report_engine import generate_structured_report
    report = generate_structured_report(data, case_id=case_id)
    rdir.mkdir(parents=True, exist_ok=True)
    import json
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return JSONResponse(content=report)



# ──────────────────────────────────────────────────────────────────────────────
# GET /heatmaps/{job_id}  — list all Grad-CAM frame names
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/heatmaps/{job_id}", tags=["inference"])
async def list_heatmaps(job_id: str) -> dict:
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, f"Job '{job_id}' not found.")
    gdir = gradcam_dir(job_id)
    files = sorted(p.name for p in gdir.glob("*.jpg"))
    return {"job_id": job_id, "frames": files, "count": len(files)}


# ──────────────────────────────────────────────────────────────────────────────
# GET /heatmap/{job_id}/{name}  — stream one Grad-CAM JPEG
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/heatmap/{job_id}/{name}", tags=["inference"])
async def get_heatmap(job_id: str, name: str) -> FileResponse:
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, f"Job '{job_id}' not found.")
    fpath = gradcam_dir(job_id) / name
    if not fpath.exists():
        raise HTTPException(404, f"Heatmap '{name}' not found for job '{job_id}'.")
    return FileResponse(str(fpath), media_type="image/jpeg")


# ──────────────────────────────────────────────────────────────────────────────
# Reports & Deliverables Endpoints
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/api/reports/presentation", tags=["reports"])
@app.get("/api/presentation/pptx", tags=["reports"])
async def download_presentation():
    pptx_path = CFG.PROJECT_ROOT / "reports" / "X_Forge_Forensics_Presentation.pptx"
    if not pptx_path.exists():
        import generate_pptx
        generate_pptx.create_presentation()
    return FileResponse(
        str(pptx_path),
        filename="X_Forge_Forensics_Presentation.pptx",
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation"
    )

@app.get("/api/reports/metric-plots-pdf", tags=["reports"])
async def download_metric_plots_pdf():
    pdf_path = CFG.PROJECT_ROOT / "reports" / "Research_Paper_Metric_Plots.pdf"
    if not pdf_path.exists():
        raise HTTPException(404, "Metric Plots PDF not found.")
    return FileResponse(str(pdf_path), filename="Research_Paper_Metric_Plots.pdf", media_type="application/pdf")

@app.get("/api/reports/rag-knowledge-pdf", tags=["reports"])
async def download_rag_knowledge_pdf():
    pdf_path = CFG.PROJECT_ROOT / "reports" / "X_Forge_Forensics_RAG_Knowledge_Base.pdf"
    if not pdf_path.exists():
        raise HTTPException(404, "RAG Knowledge Base PDF not found.")
    return FileResponse(str(pdf_path), filename="X_Forge_Forensics_RAG_Knowledge_Base.pdf", media_type="application/pdf")

# ──────────────────────────────────────────────────────────────────────────────
# Frontend static files & single-page application mount
# ──────────────────────────────────────────────────────────────────────────────
FRONTEND_DIR = CFG.PROJECT_ROOT / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", tags=["frontend"])
    async def serve_index():
        return FileResponse(str(FRONTEND_DIR / "index.html"))

