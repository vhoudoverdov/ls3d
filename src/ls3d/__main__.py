"""Allow invoking ls3d via ``python -m ls3d``."""
from __future__ import annotations

from ls3d.main import main

if __name__ == "__main__":
    raise SystemExit(main())
