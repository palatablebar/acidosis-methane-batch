"""Module entry point for ``python3 -m digester_methane_batch``."""

from __future__ import annotations

import sys

from .cli import main


def run_entrypoint() -> int:
    """Invoke the package CLI and normalize non-zero exit codes."""
    code = main(sys.argv[1:])
    if not isinstance(code, int):
        return 1
    return code


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
