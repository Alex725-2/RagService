#!/bin/sh
set -eu

cd "$(dirname "$0")"
compose() {
    docker compose --env-file .env --env-file web.env \
        -f ml-src/deploy/compose.ghcr.yaml \
        -f ml-src/deploy/compose.fornex-compact.json \
        -f "$PWD/compose.ml-rag.yaml" "$@"
}

case "${1:-}" in
    up)
        docker network inspect mlpricepredictor-rag-api >/dev/null
        compose config --quiet
        compose up -d --no-deps --no-build --pull never --wait --wait-timeout 120 backend frontend
        curl -fsS --max-time 10 http://127.0.0.1:18082/ready >/dev/null
        curl -fsS --max-time 10 http://127.0.0.1:18082/api/v1/rag/diagnostics/settings
        ;;
    stop)
        compose stop frontend backend
        ;;
    status)
        compose ps
        ;;
    *)
        echo 'Usage: sh web.sh up|stop|status' >&2
        exit 2
        ;;
esac
