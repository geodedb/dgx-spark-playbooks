#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
static() {
    for file in scripts/*.sh automated-tests/*.sh; do bash -n "$file"; done
    python3 automated-tests/check_static.py
    scripts/profile.sh config
    echo "PASS: Docker Compose configuration"
}
case "${1:-all}" in
    static) static ;;
    live) scripts/profile.sh smoke ;;
    all) static; scripts/profile.sh smoke ;;
    *) echo 'Usage: test_sonny_embedding_profile.sh [static|live|all]' >&2; exit 2 ;;
esac
