# Run local search models for Sonny

Use this playbook to check embeddings and search ranking with Lanning on a
Linux development machine. It uses the same two public model revisions as
Lanning's integration tests. The models run on the CPU. No Geode password,
model service account, cloud model or GPU is required. This does not turn on
model execution for any organization.

## Start here

Use a non-root Linux account with Docker Engine, Compose v2 or later,
Make, Bash, Python 3.11 or later, OpenSSL and curl. Reserve 3 GiB of memory
for the container. The first start downloads a pinned Python image, hashed
wheels and about 225 MB of public model files. Use a private development
machine and a local Docker daemon.

From the repository root run

```sh
make sonny-embedding-static
make sonny-embedding
make sonny-embedding-smoke
```

Startup waits for both models to answer a warmup batch. The smoke test prints
a PASS line for each group of checks and exits on the first failure. Stop the
service with `make sonny-embedding-down`. To keep another local copy running,
choose a different `SONNY_PORT`, `SONNY_STATE` and `COMPOSE_PROJECT_NAME`
before starting, testing and stopping this copy.

The local port defaults to `127.0.0.1:8443`. The scripts create a private
directory under `${XDG_STATE_HOME:-$HOME/.local/state}/sonny-embedding-profile`.
Set `SONNY_STATE` to an absolute path outside the checkout to change it.
Keep the directory at mode 0700 and its files at 0600. The generated bearer
token, TLS private key and 14-day self-signed loopback certificate stay in
that directory. Compose mounts them as files. Do not paste them into shell
history, logs, environment files or repository content. Only the public
model commits belong in `assets/compose/.env.example`.

## Check a running service

```sh
state=${SONNY_STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/sonny-embedding-profile}
base=https://127.0.0.1:${SONNY_PORT:-8443}
curl -qfsS --noproxy '*' --cacert "$state/tls.crt" "$base/health"
curl -qfsS --noproxy '*' --cacert "$state/tls.crt" "$base/ready"
```

Health reports the model, revision, dimension and cosine metric. Ready
returns 503 during warmup or after a load failure. Inference and model
information require the bearer token. The live smoke test reads the token
file directly and sends only synthetic inputs to the loopback address.
Requests accept 1–32 inputs, at most 16,384 characters per input and
512 KiB per request. The tokenizer truncates each sequence or pair to 512
tokens. The service processes batches of four, accounts for unpadded tokens
in `x-compute-tokens` and returns 429 when its queue is full.

| Operation | Request | Answer |
| --- | --- | --- |
| `POST /embed` | `texts` array | L2-normalized vectors in input order and the embedding identity |
| `POST /rerank` | `query`, `documents` and optional `top_n` | Scored document indices from most to least relevant and the ranking identity |
| `GET /tei/{embed,rerank}/info` | No body | TEI-compatible release identity, model type and batch bound |
| `POST /tei/embed/embed` | `inputs` with `normalize` and `truncate` set to true | Vector array |
| `POST /tei/rerank/rerank` | `query` and `texts` with truncation enabled, raw scores and text disabled | Scores indexed by input position |

## Verify with Lanning

In a Lanning checkout with SONNY-675 support and its Go dependencies
installed, set `state` and `base` as above and run the following block.
The token file is accepted only when both routes have the same HTTPS
origin. Trust the development certificate only for this test process.

```sh
(
  export SSL_CERT_FILE="$state/tls.crt"
  export LANNING_IT_ENCODER_TOKEN_FILE="$state/api_token"
  export LANNING_IT_EMBED_URL="$base/tei/embed"
  export LANNING_IT_EMBED_MODEL=BAAI/bge-small-en-v1.5
  export LANNING_IT_EMBED_REVISION=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
  export LANNING_IT_EMBED_DIMENSION=384
  export LANNING_IT_RERANK_URL="$base/tei/rerank"
  export LANNING_IT_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2
  export LANNING_IT_RERANK_REVISION=233902d25c440f23af6f7d6e94d2946bac0bee0a
  go test -count=1 -race -tags integration -v ./internal/platform/encoders
)
```

## Validated facts

| Check on 2026-12-31 | Result |
| --- | --- |
| Linux AMD64 CPU, Compose 5.8.1 | Both warmups passed over a read-only container filesystem |
| [BGE small English v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) | MIT, 384-dimensional CLS vectors, cosine similarity |
| [MS MARCO MiniLM L6 v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) | Apache-2.0, sigmoid scores, issue creation ranked first |
| Lanning encoder suite | 5 runs of 43 checks passed, including 70 inputs, 653 tokens, cancellation and usage limits |
| ARM64 | Dependency lock resolved. A physical Spark run remains unverified. |

The profile adapts the Compose launch pattern from txt2kg and the separate
model service from vLLM. It uses the reviewed tokenizer and ONNX graphs
only. The UI, database and sample query code stay outside the service.
The container has a local bridge network and a loopback host port. Treat it
as a development tool. Keep private prompts and production data out.

## Changes and rollback

For model changes, review both upstream licenses and commit hashes. Update
`assets/services/sonny-embed/pins.py` with the exact graph and tokenizer
sizes and SHA-256 digests, then update the revision file and Lanning pins
together. Rebuild dependency locks from `requirements.in` using
`uv pip compile --python-version 3.13 --only-binary :all: --generate-hashes
--no-header --no-annotate` for both Linux platforms. Compare both results.
CI checks the lock, Compose and revision rules on each merge request.
The optional live job is for a protected, dedicated Spark shell runner.

If warmup fails, stop the service and check the file ownership, model
digests and available memory. If a certificate expires, stop the service
and choose a fresh private state directory to generate a new pair and token.
Do not disable certificate verification. To roll back, stop this project
with its original settings, check out the last reviewed revision in a
separate worktree, select a fresh private state directory and repeat the
start and smoke commands. No database or production release changes are
needed.
