#!/bin/sh
# How fast the engine is on this machine
cd "$(dirname "$0")/.."
exec .venv/bin/python -m siri_ru.bench russian.txt
