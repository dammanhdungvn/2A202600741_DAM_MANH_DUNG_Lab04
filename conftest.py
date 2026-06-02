"""
conftest.py — pytest configuration for the OrderDesk lab.

Adds the project root to sys.path so all packages (src, solution, simple_solution)
are importable without explicit installation.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
