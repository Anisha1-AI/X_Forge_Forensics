#!/usr/bin/env python3
r"""
Start the FastAPI server.

  python start_api.py
  python start_api.py --host 0.0.0.0 --port 8000 --reload

Uvicorn loads api.main:app from D:\NEW_FORENISC.
"""
import argparse
import sys
from pathlib import Path

# Ensure project root is on the path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Forensic Media Authentication API server")
    ap.add_argument("--host",   default="127.0.0.1")
    ap.add_argument("--port",   type=int, default=8000)
    ap.add_argument("--reload", action="store_true",
                    help="Hot-reload on code changes (dev mode)")
    ap.add_argument("--workers", type=int, default=1,
                    help="Number of uvicorn workers (keep 1 for single GPU)")
    args = ap.parse_args()

    print(f"[start_api] Starting server at http://{args.host}:{args.port}")
    print(f"[start_api] Docs: http://{args.host}:{args.port}/docs")

    uvicorn.run(
        "api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers,
        log_level="info",
    )
