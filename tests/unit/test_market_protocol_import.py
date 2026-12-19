"""CI guard: the backend's ``market_protocol`` is the libs/market-protocol package.

The core project's editable install puts ``src`` first on the path, so a copy
left under ``src/`` would shadow the package and the backend would run a
protocol other services never see.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = (REPO_ROOT / "libs" / "market-protocol").resolve()
for module_name in list(sys.modules):
    if module_name == "market_protocol" or module_name.startswith("market_protocol."):
        del sys.modules[module_name]
sys.path[:] = [
    path
    for path in sys.path
    if Path(path or ".").resolve() != PACKAGE_ROOT
]
sys.path.insert(0, str(PACKAGE_ROOT))

market_protocol = importlib.import_module("market_protocol")


def test_market_protocol_is_the_package_not_a_copy_under_src():
    package = Path(market_protocol.__file__).resolve()
    assert REPO_ROOT / "libs" / "market-protocol" in package.parents
    # Sources, not the directory: a checkout that switched branches keeps the
    # old copy's __pycache__, which shadows nothing.
    assert not list((REPO_ROOT / "src" / "market_protocol").rglob("*.py"))
