"""Lets `from src.data import ...` work while files stay in each member's folder."""
from pathlib import Path

_root = Path(__file__).resolve().parent
__path__ += [str(_root / "Fatma"), str(_root / "Malak" / "src"), str(_root / "Hend")]
