"""Start the project's native Phyzoic CLI with the active host-compatible Python."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "learner/src")]
os.environ.setdefault("INSTANTTRACK_DATA_DIR", str(ROOT / "data"))

if __name__ == "__main__":
    from phyzoic_instanttrack.cli import main
    sys.exit(main())
