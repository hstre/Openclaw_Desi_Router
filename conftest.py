"""Pin the repo root on sys.path so `integrations...` and `desi_router...`
import cleanly no matter where pytest is invoked from."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
