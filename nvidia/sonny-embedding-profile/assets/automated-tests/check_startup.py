# SPDX-License-Identifier: Apache-2.0
"""Run in a separate container with no network or host secrets."""

import os
import secrets
import sys
import time
from pathlib import Path

from app import create_app
from pins import MODELS

for kind, model in MODELS.items():
    os.environ[f"SONNY_{kind.upper()}_MODEL_REVISION"] = model["revision"]
for kind in MODELS:
    name = f"SONNY_{kind.upper()}_MODEL_REVISION"
    for bad in ("", "main", "v1", "0" * 40):
        os.environ[name] = bad
        try:
            create_app()
        except ValueError as exc:
            if name not in str(exc):
                raise
        else:
            sys.exit(f"FAIL: accepted an unreviewed {name}")
    os.environ[name] = MODELS[kind]["revision"]
print("PASS: service refused all eight unreviewed revision settings")
try:
    create_app()
except FileNotFoundError:
    print("PASS: service refused startup without a token file")
else:
    sys.exit("FAIL: started without a bearer token")

# The token exists only in this test container's small, private tmpfs.
Path("/run/secrets/api_token").write_text(secrets.token_hex(32))
service = create_app()
client = service.test_client()
for _ in range(60):
    response = client.get("/ready")
    if response.status_code != 503:
        sys.exit("FAIL: missing models reported ready")
    if response.json["status"] == "unavailable":
        break
    time.sleep(0.05)
else:
    sys.exit("FAIL: missing model startup did not finish")
if client.get("/health").status_code != 503:
    sys.exit("FAIL: missing models reported healthy")
print("PASS: missing models failed readiness and health as expected")
