#!/bin/sh
# siri-ru (Python engine): a venv with the engine and its dependencies, then a short
# synthesis as a self-test.  Run in the directory this script is in.
set -e
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
"$PYTHON" -m venv .venv
.venv/bin/pip install --quiet --disable-pip-version-check -r requirements.txt
echo "siri-ru is installed in $(pwd)/.venv; a self-test:"
.venv/bin/python -m siri_ru -o selftest.wav "Привет, мир!" && rm -f selftest.wav
echo "serve.sh starts the speech server on port 9000; generate.sh speaks a text; see README.md"
