#!/bin/sh
# The speech server on 0.0.0.0:9000 (every machine on the network): `serve.sh [host] [port] [workers]`
cd "$(dirname "$0")/.."
HOST=${1:-0.0.0.0}; PORT=${2:-9000}; WORKERS=${3:-1}
exec .venv/bin/python -m siri_ru --bind "$HOST" --port "$PORT" --workers "$WORKERS"
