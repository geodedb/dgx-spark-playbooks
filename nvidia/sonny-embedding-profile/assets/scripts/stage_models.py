# SPDX-License-Identifier: Apache-2.0
"""Cache public model files before starting the offline service."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "services" / "sonny-embed")
)
from pins import files, verify


def stage(root):
    for relative, url, identity in files():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
                # Ignore curlrc and never send ambient Hugging Face credentials.
                status = subprocess.run(
                    [
                        "curl",
                        "-qfsL",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "--connect-timeout",
                        "15",
                        "--max-time",
                        "600",
                        "--retry",
                        "2",
                        "--max-filesize",
                        str(identity[0]),
                        url,
                    ],
                    stdout=tmp,
                    check=False,
                )
                if status.returncode:
                    sys.exit(
                        f"Download failed for {relative} (curl {status.returncode})"
                    )
                verify(Path(tmp.name), identity)
                os.link(tmp.name, path)
        verify(path, identity)
        print(f"Verified {relative} {identity[1]}", flush=True)


if __name__ == "__main__":
    stage(Path(os.environ["SONNY_STATE"]) / "models")
