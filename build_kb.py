"""CLI entrypoint to rebuild normalized chunks and merged manifests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
REBUILD_SCRIPT = ROOT_DIR / "scripts" / "rebuild_all.sh"


def main() -> int:
    """Invoke the deterministic dataset normalization and merge pipeline."""
    if not REBUILD_SCRIPT.exists():
        print(f"Missing rebuild script: {REBUILD_SCRIPT}", file=sys.stderr)
        return 1
    completed = subprocess.run(["bash", str(REBUILD_SCRIPT)], cwd=ROOT_DIR, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
