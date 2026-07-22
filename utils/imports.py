"""
Dynamic import helper for modules in directories with digit-prefixed names.

Usage:
    from utils.imports import load_module
    dl = load_module("00_download/download_kaggle_aqi.py")
    df = dl.load_city_day()
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_module(rel_path: str):
    """
    Load a Python module from a repo-relative path.

    Works even when the parent directory name starts with a digit
    (which is illegal for regular `import` statements).

    Example:
        m = load_module("00_download/download_kaggle_aqi.py")
        df = m.load_city_day()
    """
    abs_path = ROOT / rel_path
    module_name = abs_path.stem + "_" + abs_path.parent.name.replace("-", "_")
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, abs_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {abs_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod
