"""Package version resolution.

Canonical version lives in `pyproject.toml` (`[project].version`). Installed
distributions expose it via importlib.metadata; editable checkouts fall back to
reading `pyproject.toml` so release metadata never invents a second source.
"""

from __future__ import annotations

import tomllib
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGE_DIST_NAME = "local-inference-platform"


@lru_cache(maxsize=1)
def get_package_version() -> str:
    try:
        return version(PACKAGE_DIST_NAME)
    except PackageNotFoundError:
        return _version_from_pyproject()


def _version_from_pyproject() -> str:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    return str(data["project"]["version"])
