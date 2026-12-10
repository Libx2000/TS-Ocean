from pathlib import Path
import json,sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
for part in ['core','compat/forecast','compat/forecast/vendor','compat/diagnostics']:
    sys.path.insert(0,str(ROOT/part))
@pytest.fixture
def cfg():return json.loads((ROOT/'configs/paper.json').read_text())
