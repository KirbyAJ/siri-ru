"""Where the voice and the dictionaries are.

`$SIRI_RU_ASSETS` when it is set, else the directory `assets` next to the package (a
distribution is the package next to `assets/`), else next to the Python that runs (a venv
with `assets/` beside its `bin/`), else `assets` in the working directory - which is how the
tests, the bench and the examples find them when run from the repository.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DIR_NAME = "assets"

_found: list[Path] | None = None


def find() -> Path:
    """The assets directory.  The error says where was looked."""
    candidates: list[Path] = []
    env = os.environ.get("SIRI_RU_ASSETS")
    if env:
        candidates.append(Path(env))
    # the package sits in <dir>/siri_ru: a distribution has assets/ next to it
    candidates.append(Path(__file__).resolve().parent.parent / DIR_NAME)
    exe = Path(sys.executable).resolve()
    if exe.parent.name != os.curdir:
        candidates.append(exe.parent / DIR_NAME)
        # a venv: assets/ next to the venv's bin/
        candidates.append(exe.parent.parent / DIR_NAME)
    candidates.append(Path(DIR_NAME))
    for p in candidates:
        if p.is_dir():
            return p
    looked = []
    for p in candidates:
        looked.append(str(p if p.is_absolute() else Path.cwd() / p))
    raise FileNotFoundError(f"{DIR_NAME} directory not found: looked in {', '.join(looked)}")


def dir() -> Path:
    """The assets directory, found once."""
    global _found
    if _found is None:
        _found = [find()]
    return _found[0]


def voice_dir() -> Path:
    """The voice: `assets/voice`."""
    voice = dir() / "voice"
    if not voice.is_dir():
        raise FileNotFoundError(f"no voice in the assets: {str(voice)!r} is not a directory")
    return voice


def stress_dict() -> Path | None:
    """The generated stress dictionary when it is built: `$SIRI_RU_STRESS_DICT`, else
    `assets/stress-ru.txt`."""
    from .stress_dict import FILE_NAME

    p = os.environ.get("SIRI_RU_STRESS_DICT")
    if p:
        return Path(p)
    try:
        return dir() / FILE_NAME
    except FileNotFoundError:
        return None


def stress_overrides() -> Path:
    """The user's overrides of that dictionary, `assets/stress-ru-overrides.txt`.  It comes
    with siri-ru, so it has to be there."""
    from .stress_dict import OVERRIDES_FILE_NAME

    return _required(OVERRIDES_FILE_NAME)


def hard_e() -> Path:
    """The words in which е is said as э, `assets/hard-e-ru.txt`.  It comes with siri-ru too."""
    from .hard_e import FILE_NAME

    return _required(FILE_NAME)


def e_to_yo() -> Path:
    """The е-as-ё list, `assets/e-to-yo-ru-overrides.txt`.  It comes with siri-ru too."""
    from .e_to_yo import FILE_NAME

    return _required(FILE_NAME)


def _required(file_name: str) -> Path:
    d = dir()
    path = d / file_name
    if not path.is_file():
        raise FileNotFoundError(f"{file_name} is missing from the assets ({d}); it comes with siri-ru")
    return path
