# SPDX-License-Identifier: Apache-2.0
"""Exercise the running local service with generated inputs only."""

import json
import math
import os
import ssl
import sys
from http.client import HTTPSConnection
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "services" / "sonny-embed")
)
from pins import BATCH_LIMIT, DIMENSION, MODELS


def require(condition, message):
    if not condition:
        sys.exit(f"FAIL: {message}")


def check():
    state = Path(os.environ["SONNY_STATE"])
    port = int(os.environ["SONNY_PORT"])
    ctx = ssl.create_default_context(cafile=str(state / "tls.crt"))
    token = (state / "api_token").read_text().strip()

    def call(path, payload=None, *, authorized=True, expected=200):
        conn = HTTPSConnection("127.0.0.1", port, context=ctx, timeout=20)
        headers = {"Content-Type": "application/json"}
        if authorized:
            headers["Authorization"] = "Bearer " + token
        try:
            if payload is None:
                conn.request("GET", path, headers=headers)
            else:
                conn.request("POST", path, json.dumps(payload), headers)
            resp = conn.getresponse()
            require(
                resp.status == expected,
                f"{path} answered {resp.status}, expected {expected}",
            )
            if payload and expected == 200:
                require(
                    int(resp.getheader("x-compute-tokens", "0")) > 0, f"{path} usage"
                )
            return json.loads(resp.read())
        finally:
            conn.close()

    health = call("/health", authorized=False)
    expect = {
        "status": "healthy",
        "embed": dict(MODELS["embed"], dim=DIMENSION, metric="cosine"),
        "rerank": MODELS["rerank"],
    }
    require(health == expect, "unexpected identity or dimension")
    require(
        call("/ready", authorized=False) == {"status": "ready"}, "warmup incomplete"
    )
    print("PASS: TLS, model identities, dimensions and readiness")

    for kind, type_name in (("embed", "embedding"), ("rerank", "reranker")):
        info = call(f"/tei/{kind}/info")
        require(info["model_id"] == MODELS[kind]["model"], f"{kind} model")
        require(info["model_sha"] == MODELS[kind]["revision"], f"{kind} revision")
        require(type_name in info["model_type"], f"{kind} route")
        require(info["max_client_batch_size"] == BATCH_LIMIT, f"{kind} batch size")
    call("/embed", {"texts": ["example"]}, authorized=False, expected=401)
    call("/tei/rerank/info", authorized=False, expected=401)
    call("/embed", {"texts": []}, expected=400)
    call("/embed", {"texts": ["sample"] * (BATCH_LIMIT + 1)}, expected=400)
    call("/rerank", {"query": "q", "documents": ["document"], "top_n": 2}, expected=400)
    call(
        "/tei/embed/embed",
        {"inputs": ["text"], "normalize": False, "truncate": True},
        expected=400,
    )
    print("PASS: authorization, supported options and request bounds")

    texts = [
        "create an issue",
        "weather today",
        "list files",
        "search",
        "create an issue",
    ]
    doc = call("/embed", {"texts": texts})
    require(doc["model"] == MODELS["embed"]["model"], "vector attribution")
    require(doc["revision"] == MODELS["embed"]["revision"], "vector revision")
    require(doc["dim"] == DIMENSION, "declared vector dimension")
    vectors = doc["embeddings"]
    require(len(vectors) == len(texts), "batch length")
    for vector in vectors:
        require(
            len(vector) == DIMENSION and abs(math.hypot(*vector) - 1) < 1e-4,
            "normalization",
        )
    require(math.dist(vectors[0], vectors[-1]) < 1e-4, "microbatch order")
    raw = call(
        "/tei/embed/embed", {"inputs": texts, "normalize": True, "truncate": True}
    )
    require(vectors == raw, "TEI vector disagreement")
    print("PASS: multi-batch vectors, order, L2 normalization and usage")

    query = "how to open a new issue in GitLab"
    docs = ["Read the weather forecast", "Create an issue in GitLab"] * 3
    ranked = call("/rerank", {"query": query, "documents": docs, "top_n": 3})
    require(ranked["model"] == MODELS["rerank"]["model"], "rerank attribution")
    require(ranked["revision"] == MODELS["rerank"]["revision"], "rerank revision")
    raw = call(
        "/tei/rerank/rerank",
        {
            "query": query,
            "texts": docs,
            "raw_scores": False,
            "truncate": True,
            "return_text": False,
        },
    )
    require(len(raw) == len(docs) and raw[:3] == ranked["results"], "rerank top_n")
    require(sorted(row["index"] for row in raw[:3]) == [1, 3, 5], "rerank relevance")
    require(all(0 <= r["score"] <= 1 for r in raw), "score range")
    require(sorted(raw, key=lambda r: (-r["score"], r["index"])) == raw, "score order")
    print("PASS: multi-batch rerank relevance, top_n, score order and usage")


if __name__ == "__main__":
    check()
