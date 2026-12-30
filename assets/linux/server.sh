#!/usr/bin/env bash
# Starts the OpenAI-compatible speech server on all network interfaces, port 9001,
# with Siri's Russian voice (Yelena).
# The binary and the `assets` folder must sit next to this file.  The firewall of the
# machine may ask once whether siri-ru may use the network.
#
# Synthesis uses one thread per CPU core: the sentences of a text are made at the same
# time, and so are requests that arrive together.  Set THREADS lower to share the machine:
#
#   THREADS=4 ./server.sh
#
# Any other option goes to siri-ru.  --split also spreads one long sentence over the
# threads: faster, but the joins of such a sentence are cross-faded and its audio is not
# reproducible sample for sample:
#
#   ./server.sh --split
#
# Test it from this or any other machine:
#   curl http://localhost:9001/v1/models
#   curl http://localhost:9001/v1/audio/speech -H "Content-Type: application/json" -d '{"model":"tts-1","input":"Hello","voice":"alloy","response_format":"aac"}' --output reply.aac
#
# response_format can be mp3 (default), aac, wav or pcm.  "model" and "voice" are ignored.
# Stop the server with Ctrl+C.

cd "$(dirname "$0")" || exit 1

threads=${THREADS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)}
echo "TTS server on http://0.0.0.0:9001 with $threads threads - keep this window open, press Ctrl+C to stop it."
exec ./siri-ru --bind 0.0.0.0 --port 9001 --threads "$threads" "$@"
