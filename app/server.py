#!/usr/bin/env python3
"""Local demo server for the Q1 Gole tracking-number reader.

Serves the static demo UI in this directory and exposes:

    GET  /              -> index.html
    GET  /<static>      -> style.css / app.js / samples/<name>.png ...
    GET  /api/health    -> {"status": "ok", "model_available": bool}
    POST /api/predict   -> multipart form field "image" (PNG/JPEG/WebP,
                           <= 10 MB); JSON response per the contract in
                           app/README.md.

The ML backend is provided separately by the coordinator as
``../src/pipeline.py`` exposing ``predict_image(path) -> dict``.
Until that file exists (or if it fails to import), /api/predict returns
HTTP 503 with ``{"error": "model not yet available"}`` — this server
never fabricates a prediction.

Run (from the repo root, with the assessment venv active):

    python app/server.py            # http://127.0.0.1:5000
    PORT=8000 python app/server.py  # custom port

Binds to 127.0.0.1 only: this is a local demo, not a public service.
"""

import importlib.util
import os
import sys
import tempfile
import traceback

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

APP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(APP_DIR)
PIPELINE_PATH = os.path.join(REPO_DIR, "src", "pipeline.py")

MAX_BYTES = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES

# Cache for the dynamically loaded pipeline module, keyed by file mtime so
# a newly added/updated src/pipeline.py is picked up without a restart.
_pipeline_cache = {"mtime": None, "predict_image": None, "error": None}


def load_predict_image():
    """Return (predict_image_callable_or_None, error_message_or_None)."""
    if not os.path.isfile(PIPELINE_PATH):
        return None, "model not yet available"
    try:
        mtime = os.path.getmtime(PIPELINE_PATH)
    except OSError:
        return None, "model not yet available"

    if _pipeline_cache["mtime"] == mtime:
        return _pipeline_cache["predict_image"], _pipeline_cache["error"]

    predict_image = None
    error = None
    try:
        # Let pipeline.py import sibling modules from src/ if it wants to.
        src_dir = os.path.dirname(PIPELINE_PATH)
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        spec = importlib.util.spec_from_file_location(
            "gole_pipeline", PIPELINE_PATH
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        predict_image = getattr(module, "predict_image", None)
        if not callable(predict_image):
            predict_image = None
            error = "model not yet available"
    except Exception:  # import-time failure in the backend
        traceback.print_exc()
        predict_image = None
        error = "model not yet available"

    _pipeline_cache.update(
        mtime=mtime, predict_image=predict_image, error=error
    )
    return predict_image, error


@app.route("/api/health", methods=["GET"])
def health():
    predict_image, _ = load_predict_image()
    return jsonify(status="ok", model_available=predict_image is not None)


@app.route("/api/predict", methods=["POST"])
def predict():
    predict_image, error = load_predict_image()
    if predict_image is None:
        return jsonify(error=error or "model not yet available"), 503

    upload = request.files.get("image") or request.files.get("file")
    if upload is None or not upload.filename:
        return jsonify(
            error="no image uploaded (expected multipart field 'image')"
        ), 400

    ext = os.path.splitext(secure_filename(upload.filename))[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify(
            error="unsupported file type %r; use PNG, JPEG or WebP" % ext
        ), 400

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="gole-label-", suffix=ext, delete=False
        ) as tmp:
            upload.save(tmp)
            tmp_path = tmp.name

        if os.path.getsize(tmp_path) == 0:
            return jsonify(error="uploaded image is empty"), 400

        result = predict_image(tmp_path)
        if not isinstance(result, dict):
            return jsonify(
                error="model backend returned an invalid result"
            ), 500
        return jsonify(result)
    except Exception:
        traceback.print_exc()
        return jsonify(error="prediction failed in the model backend"), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.errorhandler(413)
def too_large(_err):
    return jsonify(error="image too large; limit is 10 MB"), 413


@app.route("/")
def index():
    return send_from_directory(APP_DIR, "index.html")


@app.route("/<path:path>")
def static_files(path):
    # Sample images may live in app/samples/ (preferred) or, if the
    # coordinator prefers, in <repo>/samples/. Check app/ first.
    if path.startswith("samples/"):
        name = path[len("samples/"):]
        app_samples = os.path.join(APP_DIR, "samples")
        if os.path.isfile(os.path.join(app_samples, name)):
            return send_from_directory(app_samples, name)
        repo_samples = os.path.join(REPO_DIR, "samples")
        if os.path.isfile(os.path.join(repo_samples, name)):
            return send_from_directory(repo_samples, name)
        return jsonify(error="sample image not available yet"), 404

    # send_from_directory guards against path traversal outside APP_DIR.
    full = os.path.join(APP_DIR, path)
    if os.path.isfile(full):
        return send_from_directory(APP_DIR, path)
    return jsonify(error="not found"), 404


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port)
