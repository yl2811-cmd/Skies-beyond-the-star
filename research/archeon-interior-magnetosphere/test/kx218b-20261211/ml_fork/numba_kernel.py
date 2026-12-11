"""Load Numba without resolving its optional coverage integration to the legacy qualification/coverage.py script."""
from pathlib import Path
import sys

legacy=Path(__file__).resolve().parents[1]/"qualification"
paths=sys.path.copy()
try:
    sys.path[:]=[p for p in paths if Path(p).resolve()!=legacy]
    from numba import njit
finally:
    sys.path[:]=paths
