"""Allow ``python -m novacart`` as a shortcut for the CLI."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
