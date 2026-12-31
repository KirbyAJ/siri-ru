#!/bin/sh
# Speak a text: `generate.sh "text" out.wav`, or `generate.sh -i text.txt out.wav`
cd "$(dirname "$0")/.."
if [ "$1" = "-i" ]; then exec .venv/bin/python -m siri_ru -i "$2" -o "$3"; fi
exec .venv/bin/python -m siri_ru -o "${2:-result.wav}" "$1"
