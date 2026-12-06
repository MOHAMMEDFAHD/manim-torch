import sys
from pathlib import Path

# The films live in gallery/, outside the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gallery"))
