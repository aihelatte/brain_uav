#!/usr/bin/env python3
"""Top-level CLI wrapper for the unified V3 multi-seed training pipeline."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from brain_uav.scripts.run_v3_pipeline import main

if __name__ == '__main__':
    raise SystemExit(main())
