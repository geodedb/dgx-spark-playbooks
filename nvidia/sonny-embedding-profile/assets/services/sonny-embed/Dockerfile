# SPDX-License-Identifier: Apache-2.0
FROM python:3.13-slim-bookworm@sha256:e7eb637a371cde6969075753238611dfda78dc9eeea4b5790708ebf4f1addee7
ENV HOME=/tmp HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: --require-hashes -r requirements.txt \
    && python -m pip check \
    && python -c "import flask, gunicorn, numpy, onnxruntime, tokenizers"
COPY --chmod=0444 pins.py models.py app.py .
USER 65532:65532
EXPOSE 8443
CMD ["gunicorn", "--bind=0.0.0.0:8443", "--workers=1", "--threads=4", "--timeout=90", "--no-control-socket", "--worker-tmp-dir=/tmp", "--certfile=/run/secrets/tls_cert", "--keyfile=/run/secrets/tls_key", "app:create_app()"]
