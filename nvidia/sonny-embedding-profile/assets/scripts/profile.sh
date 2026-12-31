#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export SONNY_STATE=${SONNY_STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/sonny-embedding-profile}
export SONNY_PORT=${SONNY_PORT:-8443}
SONNY_UID=$(id -u)
SONNY_GID=$(id -g)
export SONNY_UID SONNY_GID
export PYTHONDONTWRITEBYTECODE=1
compose() {
    docker compose --env-file compose/.env.example -f compose/docker-compose.yml "$@"
}
case "${1:-}" in
    up)
        if [[ $SONNY_UID == 0 || $SONNY_STATE != /* || -L $SONNY_STATE ]]; then
            echo "Run as a non-root user with an absolute, private state path." >&2
            exit 1
        fi
        mkdir -p "$SONNY_STATE"
        case "$(realpath "$SONNY_STATE")/" in
            "$(realpath ../../..)"/*) echo "Keep state outside this checkout." >&2; exit 1 ;;
        esac
        if [[ ! -O $SONNY_STATE || $(stat -c %a "$SONNY_STATE") != 700 ]]; then
            echo "Use a private state directory owned by you (0700)." >&2
            exit 1
        fi
        compose config --quiet
        scripts/gen-dev-tls.sh
        python3 scripts/stage_models.py
        compose up --build --detach --wait --wait-timeout 120
        ;;
    down) compose down ;;
    status) compose ps ;;
    config) compose config --quiet ;;
    smoke)
        image=$(compose images --quiet sonny-embed)
        [[ -n "$image" ]] || { echo "Start the profile before running the smoke test." >&2; exit 1; }
        docker run --rm -i --network none --read-only \
            --tmpfs /run/secrets:rw,nosuid,noexec,size=1m,mode=0700,uid=65532,gid=65532 \
            --tmpfs /tmp:rw,nosuid,noexec,size=16m "$image" python - <automated-tests/check_startup.py
        python3 automated-tests/check_live.py
        ;;
    *) echo "Usage: scripts/profile.sh up|down|status|config|smoke" >&2; exit 2 ;;
esac
