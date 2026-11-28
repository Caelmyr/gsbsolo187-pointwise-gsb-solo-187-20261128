#!/usr/bin/env python3
"""Run the balance regression suite with real pytest when present, else the stdlib shim."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# Allow running under "python -I" where PYTHONPATH is ignored.
for candidate in ("/opt/pointwise-env/site-packages",):
    if Path(candidate).exists():
        sys.path.append(candidate)
# Make the application package importable when tests run from a fresh checkout.
repo_root = HERE.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

try:
    import pytest  # noqa: F401
except ModuleNotFoundError:
    import pytest_shim
    pytest_shim.main()
else:
    sys.exit(pytest.main([str(HERE / "test_balance_witness.py"), "-v"]))
