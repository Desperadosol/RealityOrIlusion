"""Live demo: upload an original and a query photo, watch every pipeline step, get the verdict.

Run from anywhere:
    .venv/bin/python demo/app.py            # then open http://127.0.0.1:8000
    .venv/bin/python demo/app.py --host 0.0.0.0 --port 8000   # reachable from other devices on the network

The analysis runs the same code as predict.py (roi.trace.run_trace) in a background thread and
streams each step to the browser with server-sent events as soon as it is computed.
"""
import argparse
import json
import logging
import os
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from roi.config import Config
from roi.trace import normalise_size, run_trace

DEMO = Path(__file__).resolve().parent
EXAMPLES = DEMO / "examples"
MAX_UPLOAD_MB = 40
MIN_WIDTH_PX = 300
JOB_TTL_S = 15 * 60
KEEPALIVE_S = 15
IMAGE_FIELDS = ("reference", "query")

log = logging.getLogger("demo")


class InputError(ValueError):
    """A problem with the user's input, shown to them as-is."""


@dataclass
class Job:
    id: str
    created: float = field(default_factory=time.time)
    events: queue.Queue = field(default_factory=queue.Queue)


def decode_image(data: bytes, name: str) -> np.ndarray:
    if not data:
        raise InputError(f"The {name} photo is missing.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise InputError(f"The {name} photo could not be read as an image (use JPG or PNG).")
    if img.shape[1] < MIN_WIDTH_PX:
        raise InputError(f"The {name} photo is too small ({img.shape[1]} px wide; at least {MIN_WIDTH_PX} px needed).")
    return normalise_size(img)


def load_examples() -> list[dict]:
    index = EXAMPLES / "index.json"
    if not index.exists():
        return []
    with open(index) as f:
        return json.load(f)


def read_example(example_id: str) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    known = {e["id"] for e in load_examples()}
    if example_id not in known:                       # whitelist: never build paths from raw user input
        raise InputError("Unknown example.")
    folder = EXAMPLES / example_id
    ref = cv2.imread(str(folder / "reference.jpg"), cv2.IMREAD_COLOR)
    query = cv2.imread(str(folder / "query.jpg"), cv2.IMREAD_COLOR)
    if ref is None or query is None:
        raise InputError("Example images are missing on the server.")
    truth = None
    change = cv2.imread(str(folder / "change_mask.png"), cv2.IMREAD_GRAYSCALE)
    valid = cv2.imread(str(folder / "valid_mask.png"), cv2.IMREAD_GRAYSCALE)
    if change is not None and valid is not None:
        truth = (change > 127, valid > 127)
    return ref, query, truth


def resolve_config(cfg: Config) -> Config:
    """Make the reference-pool path absolute so the app works from any working directory."""
    if cfg.ref_pool_index and not os.path.isabs(cfg.ref_pool_index):
        return replace(cfg, ref_pool_index=str(ROOT / cfg.ref_pool_index))
    return cfg


def create_app(cfg: Config | None = None) -> Flask:
    cfg = resolve_config(cfg or Config())
    app = Flask(__name__, static_folder=str(DEMO / "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    jobs: dict[str, Job] = {}
    jobs_lock = threading.Lock()
    worker = threading.Semaphore(1)               # the analysis is CPU-heavy: one at a time

    def start_job(ref: np.ndarray, query: np.ndarray, truth) -> str:
        job = Job(uuid.uuid4().hex)
        with jobs_lock:
            for old in [j for j in jobs.values() if time.time() - j.created > JOB_TTL_S]:
                jobs.pop(old.id, None)
            jobs[job.id] = job
        threading.Thread(target=run_job, args=(job, ref, query, truth), daemon=True).start()
        return job.id

    def run_job(job: Job, ref: np.ndarray, query: np.ndarray, truth) -> None:
        if not worker.acquire(blocking=False):
            job.events.put({"type": "status", "message": "Waiting for the previous analysis to finish..."})
            worker.acquire()
        try:
            job.events.put({"type": "status", "message": "Analysing..."})
            run_trace(ref, query, cfg, lambda step: job.events.put({"type": "step", "step": step.to_json()}), truth)
            job.events.put({"type": "done"})
        except Exception:
            log.exception("analysis failed for job %s", job.id)
            job.events.put({"type": "error", "message": "The analysis failed unexpectedly. "
                                                        "Please check the photos and try again."})
        finally:
            worker.release()
            job.events.put(None)

    @app.errorhandler(InputError)
    def input_error(exc: InputError):
        return jsonify({"error": str(exc)}), 400

    @app.errorhandler(413)
    def too_large(_exc):
        return jsonify({"error": f"The upload is too large (limit {MAX_UPLOAD_MB} MB in total)."}), 413

    @app.get("/")
    def index():
        return send_from_directory(DEMO / "static", "index.html")

    @app.get("/api/status")
    def status():
        pool = bool(cfg.ref_pool_index) and os.path.exists(cfg.ref_pool_index) and cfg.ref_pool_k > 0
        return jsonify({"extra_references": pool, "k": cfg.ref_pool_k if pool else 0})

    @app.get("/api/examples")
    def examples():
        return jsonify(load_examples())

    @app.get("/api/examples/<example_id>/<which>.jpg")
    def example_image(example_id: str, which: str):
        if which not in IMAGE_FIELDS or example_id not in {e["id"] for e in load_examples()}:
            return jsonify({"error": "not found"}), 404
        return send_from_directory(EXAMPLES / example_id, f"{which}.jpg")

    @app.post("/api/analyze")
    def analyze():
        ref = decode_image(request.files["reference"].read() if "reference" in request.files else b"", "original")
        query = decode_image(request.files["query"].read() if "query" in request.files else b"", "query")
        return jsonify({"job": start_job(ref, query, None)})

    @app.post("/api/examples/<example_id>/analyze")
    def analyze_example(example_id: str):
        ref, query, truth = read_example(example_id)
        return jsonify({"job": start_job(ref, query, truth)})

    @app.get("/api/stream/<job_id>")
    def stream(job_id: str):
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "Unknown or expired analysis."}), 404

        def events():
            while True:
                try:
                    event = job.events.get(timeout=KEEPALIVE_S)
                except queue.Empty:
                    yield ": keepalive\n\n"
                    continue
                if event is None:
                    with jobs_lock:
                        jobs.pop(job.id, None)
                    return
                yield f"data: {json.dumps(event)}\n\n"

        return Response(events(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    app = create_app()
    print(f"Reality or Illusion demo: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
