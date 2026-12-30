#!/usr/bin/env bash
# Produces russian.wav from russian.txt (the opening of Pushkin's Ruslan and Lyudmila,
# "U lukomorya dub zelyonyj") with Siri's Russian voice.
# The binary and the `assets` folder must sit next to this file.

cd "$(dirname "$0")" || exit 1

./siri-ru --seed 7 -i russian.txt -o russian.wav || { echo; echo "FAILED - see the message above."; exit 1; }

echo
echo "Done: russian.wav (24 kHz, 16-bit mono)"
