import sys
from pathlib import Path

# Tests laufen auch ohne `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
