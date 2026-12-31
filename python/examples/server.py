"""The OpenAI-compatible speech server, as `python -m siri_ru --bind` starts it.

    python examples/server.py 0.0.0.0 9000
    curl localhost:9000/v1/audio/speech -H "Content-Type: application/json" \\
         -d '{"model":"tts-1","input":"Привет","voice":"alloy","response_format":"aac"}' --output reply.aac
"""

import sys

from siri_ru import assets, server
from siri_ru.voice import SiriVoice


def main() -> None:
    args = sys.argv[1:]
    host = args[0] if args else "127.0.0.1"
    port = int(args[1]) if len(args) > 1 else 9000
    voice = SiriVoice.load(assets.voice_dir())
    try:
        server.serve(server.Server(voice=voice, host=host, port=port, workers=1, rate=1.0, pitch=1.0, seed=42, temp=1.0, trim=True))
    except (OSError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
