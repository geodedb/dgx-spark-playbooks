#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
cd "${SONNY_STATE:?Set a private external directory first}"
if [[ ! -e tls.key && ! -e tls.crt ]]; then
    openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes \
        -days 14 -keyout tls.key -out tls.crt -subj '/CN=localhost' \
        -addext 'subjectAltName=DNS:localhost,IP:127.0.0.1' \
        -addext 'extendedKeyUsage=serverAuth' -addext 'basicConstraints=critical,CA:FALSE'
fi
if [[ ! -e api_token ]]; then
    (set -C; openssl rand -hex 32 >api_token)
fi
for item in tls.key tls.crt api_token; do
    if [[ ! -s "$item" || ! -O "$item" || -L "$item" || "$(stat -c %a "$item")" != 600 ]]; then
        echo "Check owner and permissions (0600) for $item in the private state directory." >&2
        exit 1
    fi
done
openssl x509 -in tls.crt -checkend 60 -noout >/dev/null || {
    echo "Rotate both files in the TLS pair before starting." >&2
    exit 1
}
