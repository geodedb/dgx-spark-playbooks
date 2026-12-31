# SPDX-License-Identifier: Apache-2.0
"""The complete model allowlist, shared by staging and startup."""

import hashlib
import os
from pathlib import Path

# Model names and revisions match Lanning's encoders-real-model release check.
# Only the frozen ONNX graph and tokenizer are needed. No repository code runs.
DIMENSION = 384
BATCH_LIMIT = 32
MODELS = {
    "embed": {
        "model": "BAAI/bge-small-en-v1.5",
        "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    },
    "rerank": {
        "model": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "revision": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    },
}
GRAPHS = {
    "embed": (
        133093490,
        "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    ),
    "rerank": (
        91011230,
        "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
    ),
}
# Both graphs use the same BERT tokenizer, verified separately at each revision.
TOKENIZER = (711396, "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66")


def check_revisions():
    for kind, model in MODELS.items():
        name = f"SONNY_{kind.upper()}_MODEL_REVISION"
        if os.environ.get(name) != model["revision"]:
            raise ValueError(f"{name} must match the reviewed commit in pins.py")


def files():
    for kind, model in MODELS.items():
        prefix = f"https://huggingface.co/{model['model']}/resolve/{model['revision']}"
        for name, identity in (
            ("onnx/model.onnx", GRAPHS[kind]),
            ("tokenizer.json", TOKENIZER),
        ):
            yield Path(kind) / Path(name).name, f"{prefix}/{name}", identity


def verify(path, identity):
    size, digest = identity
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing or incorrect size for {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected checksum for {path.name}")
