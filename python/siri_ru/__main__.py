"""`python -m siri_ru`: the command line.  Everything it does is in the `siri_ru` package;
this is only the entry point."""

import sys


def main() -> None:
    try:
        from .cli import run
        run()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:  # what `run` refuses, as the Rust binary's `Error: ...`
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
