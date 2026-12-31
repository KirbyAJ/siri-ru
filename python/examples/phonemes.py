"""The phonemes a text is spoken with, without running the acoustic model.

    python examples/phonemes.py "Привет, мир! И днём и ночью кот учёный."
    python examples/phonemes.py --words "Там в облаках перед народом."
    echo "text" | python examples/phonemes.py
"""

import sys

from siri_ru import assets, e_to_yo, g2p_ru, hard_e, stress_dict
from siri_ru.voice import load_phone_map

PUNCTUATION = (",", ".", ":", ";", "!", "?", "~")


def main() -> None:
    words = False
    text = ""
    for arg in sys.argv[1:]:
        if arg == "--words":
            words = True
        else:
            text += arg
    if not text:
        text = sys.stdin.read()

    # the front-end needs the voice's phoneme symbols only, not its models
    phone_map = load_phone_map(assets.voice_dir())
    stress_dict.load_overrides()
    hard_e.load()
    e_to_yo.load()
    for n, chunk in enumerate(g2p_ru.text_to_chunks(text, phone_map)):
        if words:
            # one line per word: its phonemes, the words separated by `#`
            print(f"sentence {n + 1}:")
            # the punctuation comes in groups of their own, after a `#`
            for word in (w for w in chunk.split("#") if w and w[0] not in PUNCTUATION):
                print("  " + " ".join(word))
        else:
            print(" ".join(chunk))


if __name__ == "__main__":
    main()
