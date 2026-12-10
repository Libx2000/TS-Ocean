"""Local imports without installing or modifying frozen scientific modules."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
for part in ['core','compat/forecast','compat/forecast/vendor','compat/diagnostics','preprocessing']:
    sys.path.insert(0,str(ROOT/part))
