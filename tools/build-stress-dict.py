#!/usr/bin/env python3
"""Builds assets/stress-ru.txt, the Russian stress dictionary siri-ru loads at run time.

    python3 tools/build-stress-dict.py            # download (if needed) + convert
    python3 tools/build-stress-dict.py --no-download

Source: the ruaccent dictionaries on Hugging Face (https://huggingface.co/ruaccent/accentuator),
about 3.2 million word forms with stress, compiled from Zaliznyak's accentual paradigm and
Wiktionary; published under the MIT license.  See README.md.

Output: one `word<TAB>index[<TAB>h]` line per lower-case word form, sorted in byte order:
`index` is the 0-based position of the stressed vowel, `h` marks a word whose stress depends
on context (several readings exist).  The result is meant for private use and is not committed.
"""
import argparse
import gzip
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import urllib.request

BASE = "https://huggingface.co/ruaccent/accentuator/resolve/main/dictionary"
# sha256 of the .gz downloads this script was validated against (2026-12)
SOURCES = {
    "accents.json": ("accents.json.gz", "aa460ebba90de00fbbf3d41d121961f605b98667e45efb7920f127473b15515e"),
    "omographs.json": ("omographs.json.gz", "04a9e81c68d65f65ba493fe0110f99e79087548c2beeec3032e2b66e28706f36"),
}
VOWELS = set("аеёиоуыэюя")
PAIR = re.compile(r'^\s*"([^"]+)"\s*:\s*"([^"]*)"')
HOMOGRAPH = re.compile(r'^\s*"([^"]+)"\s*:\s*\[')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def obtain(name, src_dir):
    """path of the unpacked dictionary, downloading it on first use"""
    path = os.path.join(src_dir, name)
    if os.path.exists(path):
        return path
    remote, sha = SOURCES[name]
    print(f"downloading {BASE}/{remote} ...", file=sys.stderr)
    blob = urllib.request.urlopen(f"{BASE}/{remote}", timeout=600).read()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != sha:
        sys.exit(f"{remote}: sha256 {digest} is not the version this script was validated against ({sha}); "
                 "update SOURCES in this script after checking the data.")
    os.makedirs(src_dir, exist_ok=True)
    with open(path, "wb") as f:
        f.write(gzip.decompress(blob))
    return path


def build(accents, omographs, out):
    homographs = set()
    with open(omographs, encoding="utf-8") as f:
        for line in f:
            m = HOMOGRAPH.match(line)
            if m:
                homographs.add(m.group(1).replace("-", ""))

    kept = skipped = 0
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(out) or ".", suffix=".tsv")
    with open(fd, "w", encoding="utf-8") as w, open(accents, encoding="utf-8") as f:
        for line in f:
            m = PAIR.match(line)
            if not m:
                continue
            key, val = m.group(1), m.group(2)
            # the entry is `+` in front of the stressed vowel of the key itself; anything else is noise
            if val.count("+") != 1 or val.replace("+", "") != key or not all("а" <= c <= "я" or c in "ё-" for c in key):
                skipped += 1
                continue
            word = key.replace("-", "")  # the engine looks words up without punctuation
            stress = sum(c in VOWELS for c in val[: val.index("+")])
            if stress > 254:
                skipped += 1
                continue
            w.write(f"{word}\t{stress}" + ("\th" if key in homographs else "") + "\n")
            kept += 1
    # byte order, which is what the engine's binary search expects; -u merges words that
    # differed only by a hyphen or a flag
    subprocess.run(["sort", "-u", "-o", out, tmp], env=dict(os.environ, LC_ALL="C"), check=True)
    os.remove(tmp)
    with open(out, encoding="utf-8") as f:
        unique = sum(1 for _ in f)
    return unique, len(homographs), kept - unique


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", default=os.path.join(REPO, "dict-src"), help="where the downloads are kept")
    ap.add_argument("--out", default=os.path.join(REPO, "assets", "stress-ru.txt"))
    ap.add_argument("--no-download", action="store_true", help="fail if the downloads are missing")
    a = ap.parse_args()
    try:
        accents = obtain("accents.json", a.src_dir)
        omographs = obtain("omographs.json", a.src_dir)
    except Exception as e:  # urllib errors, missing files
        if a.no_download:
            sys.exit(f"dictionary sources missing in {a.src_dir} (see README.md): {e}")
        raise
    kept, homographs, skipped = build(accents, omographs, a.out)
    print(f"{a.out}: {kept:,} word forms ({homographs:,} context-dependent), {skipped:,} duplicates merged, "
          f"{os.path.getsize(a.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
