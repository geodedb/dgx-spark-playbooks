# SPDX-License-Identifier: Apache-2.0
"""Local reference API and the subset of TEI used by Lanning."""

import hmac
import threading
from pathlib import Path

from flask import Flask, abort, jsonify, request
from models import Models
from pins import BATCH_LIMIT, DIMENSION, MODELS, check_revisions
from werkzeug.exceptions import HTTPException


def valid_text(value):
    return (
        isinstance(value, str)
        and 0 < len(value) <= 16_384
        and bool(value.strip())
        and not any(0xD800 <= ord(char) <= 0xDFFF for char in value)
    )


def batch(data, key):
    values = data.get(key)
    if not isinstance(values, list) or not 1 <= len(values) <= BATCH_LIMIT:
        abort(400)
    if not all(valid_text(value) for value in values):
        abort(400)
    return values


def payload(required, optional=(), **options):
    data = request.get_json()
    if not isinstance(data, dict) or set(data).difference(required, optional, options):
        abort(400)
    if any(data.get(key) is not value for key, value in options.items()):
        abort(400)
    return data


def create_app():
    check_revisions()
    token = Path("/run/secrets/api_token").read_bytes().strip()
    if not 32 <= len(token) <= 256 or not all(33 <= c <= 126 for c in token):
        raise ValueError("A printable bearer token is required")
    auth = b"Bearer " + token
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 512 * 1024
    slots = threading.BoundedSemaphore(3)
    busy = threading.Lock()
    ready = threading.Event()
    failed = threading.Event()
    models = None

    def load():
        nonlocal models
        try:
            models = Models()
        except Exception:  # noqa: BLE001 - never expose model loader diagnostics
            failed.set()
            app.logger.error("Model startup failed. Check model files against pins.py.")
            return
        ready.set()
        app.logger.info("Both model warmups passed")

    threading.Thread(target=load, daemon=True).start()

    @app.errorhandler(Exception)
    def error(exc):
        # Keep request bodies, parser diagnostics and headers out of logs.
        if isinstance(exc, HTTPException):
            return jsonify(error=exc.name), exc.code
        app.logger.error("Inference failed")
        return jsonify(error="Inference failed"), 500

    @app.before_request
    def authorize():
        if request.endpoint in ("health", "readiness"):
            return None
        if not hmac.compare_digest(
            request.headers.get("Authorization", "").encode(), auth
        ):
            return (
                jsonify(error="Authentication required"),
                401,
                {"WWW-Authenticate": "Bearer"},
            )
        if not ready.is_set():
            return readiness()
        return None

    @app.get("/health")
    def health():
        if failed.is_set():
            return jsonify(status="unavailable"), 503
        return jsonify(
            status="healthy",
            embed={**MODELS["embed"], "dim": DIMENSION, "metric": "cosine"},
            rerank=MODELS["rerank"],
        )

    @app.get("/ready")
    def readiness():
        if failed.is_set():
            return jsonify(status="unavailable"), 503
        if not ready.is_set():
            return jsonify(status="warming"), 503
        return jsonify(status="ready")

    @app.get("/tei/embed/info", defaults={"kind": "embed"})
    @app.get("/tei/rerank/info", defaults={"kind": "rerank"})
    def info(kind):
        return jsonify(
            model_id=MODELS[kind]["model"],
            model_sha=MODELS[kind]["revision"],
            model_type={"embedding" if kind == "embed" else "reranker": {}},
            max_client_batch_size=BATCH_LIMIT,
        )

    def run(method, *args):
        # A client can cancel while the last microbatch is still running.
        # Admit two waiting requests and keep a fourth thread free for probes.
        if not slots.acquire(blocking=False):
            abort(429)
        try:
            if not busy.acquire(timeout=5):
                abort(429)
            try:
                return method(*args)
            finally:
                busy.release()
        finally:
            slots.release()

    @app.post("/embed", defaults={"tei": False})
    @app.post("/tei/embed/embed", defaults={"tei": True})
    def embed(tei):
        if tei:
            texts = batch(payload(["inputs"], normalize=True, truncate=True), "inputs")
        else:
            texts = batch(payload(["texts"]), "texts")
        vectors, count = run(models.embed, texts)
        body = (
            vectors
            if tei
            else dict(embeddings=vectors, dim=DIMENSION, **MODELS["embed"])
        )
        return jsonify(body), 200, {"x-compute-tokens": str(count)}

    @app.post("/rerank", defaults={"tei": False})
    @app.post("/tei/rerank/rerank", defaults={"tei": True})
    def rerank(tei):
        if tei:
            data = payload(
                ["query", "texts"], raw_scores=False, return_text=False, truncate=True
            )
            documents = batch(data, "texts")
        else:
            data = payload(["query", "documents"], ["top_n"])
            documents = batch(data, "documents")
        top = data.get("top_n", len(documents))
        if (
            not valid_text(data.get("query"))
            or type(top) is not int
            or not 1 <= top <= len(documents)
        ):
            abort(400)
        results, count = run(models.rerank, data["query"], documents)
        body = results if tei else dict(results=results[:top], **MODELS["rerank"])
        return jsonify(body), 200, {"x-compute-tokens": str(count)}

    return app
