# SPDX-License-Identifier: Apache-2.0
"""Offline checks. Python 3.11+ standard library only."""

import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ASSETS = Path(__file__).resolve().parents[1]
SERVICE = ASSETS / "services" / "sonny-embed"
sys.path.insert(0, str(SERVICE))
from pins import MODELS, check_revisions, files, verify


def require(condition, message):
    if not condition:
        sys.exit(f"FAIL: {message}")


def test_pins():
    env = dict(
        line.split("=", 1)
        for line in (ASSETS / "compose/.env.example").read_text().splitlines()
        if line and not line.startswith("#")
    )
    require(
        set(env) == {f"SONNY_{key.upper()}_MODEL_REVISION" for key in MODELS},
        "revision file",
    )
    with patch.dict(os.environ, env):
        check_revisions()
    for key, revision in env.items():
        require(re.fullmatch("[0-9a-f]{40}", revision), "invalid revision")
        for bad in ("", "main", "v1.2", "0" * 40):
            with patch.dict(os.environ, {**env, key: bad}):
                try:
                    check_revisions()
                except ValueError:
                    continue
            sys.exit(f"FAIL: accepted an unreviewed {key}")
    for name, url, (size, digest) in files():
        identity = MODELS[name.parts[0]]
        prefix = f"https://huggingface.co/{identity['model']}/resolve/{identity['revision']}/"
        require(url.startswith(prefix), "floating model source")
        require(
            size > 0 and re.fullmatch("[a-f0-9]{64}", digest), "invalid model digest"
        )
    with TemporaryDirectory() as temp:
        data = Path(temp) / "sample"
        data.write_bytes(b"bad")
        try:
            verify(data, (3, "0" * 64))
        except ValueError:
            pass
        else:
            sys.exit("FAIL: accepted a corrupted model")
    print("PASS: reviewed model identities, immutable URLs and checksum enforcement")


def test_package():
    dockerfile = (SERVICE / "Dockerfile").read_text()
    require(
        re.search(r"^FROM [^ ]+@sha256:[a-f0-9]{64}$", dockerfile, re.MULTILINE),
        "floating image",
    )
    require(
        "--require-hashes" in dockerfile and "--only-binary=:all:" in dockerfile,
        "unchecked build",
    )
    lock = (SERVICE / "requirements.txt").read_text().replace("\\\n", " ")
    pins = set()
    for line in lock.splitlines():
        if not line or line.startswith("#"):
            continue
        require(
            re.fullmatch(r"[\w.-]+==[\w.+-]+(\s+--hash=sha256:[a-f0-9]{64})+", line),
            "unpinned wheel",
        )
        pins.add(line.split()[0].lower())
    for entry in (SERVICE / "requirements.in").read_text().splitlines():
        if entry and not entry.startswith("#"):
            require(entry.lower() in pins, "lock file disagrees with requirements.in")
    print("PASS: image digest and hashed dependency lock")


def test_local_config():
    compose = (ASSETS / "compose/docker-compose.yml").read_text()
    require("127.0.0.1:$" in compose and "0.0.0.0" not in compose, "non-loopback port")
    require(
        "read_only: true" in compose and "cap_drop: [ALL]" in compose,
        "container privileges",
    )
    for name in ("api_token", "tls.crt", "tls.key"):
        ref = "file: $" + "{SONNY_STATE:?set the private state path}/" + name
        require(ref in compose and not list(ASSETS.rglob(name)), f"private file {name}")
    require(
        not re.search(r"\$\{[^}]*?(?:TOKEN|PASSWORD|KEY)[^}]*?[:-][^}]*}", compose),
        "secret default",
    )
    for folder in (ASSETS / "automated-tests", SERVICE, ASSETS / "scripts"):
        for path in folder.glob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
            if path == Path(__file__).resolve():
                continue
            require(
                "_create_unverified_context" not in path.read_text(), "unverified TLS"
            )
    print("PASS: local port, read-only service, external secrets and Python syntax")


if __name__ == "__main__":
    test_pins()
    test_package()
    test_local_config()
