"""Convenience wrapper that delegates to :func:`lightweight_cli.main_lightweight`.

Mirrors :mod:`scripts.run_training`: zero orchestration logic lives
here. If you find yourself wanting to add logic, add it to
:mod:`garment_classifier.lightweight_cli` instead.
"""

from __future__ import annotations

import sys

from garment_classifier.lightweight_cli import main_lightweight


if __name__ == "__main__":
    sys.exit(main_lightweight())
