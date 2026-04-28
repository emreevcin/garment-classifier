"""Convenience wrapper for :func:`lightweight_cli.main_distillation`.

Filename matches the supervisor brief verbatim
("Create a new script: train_distillation.py"). Zero orchestration
logic lives here -- see :mod:`garment_classifier.lightweight_cli`.
"""

from __future__ import annotations

import sys

from garment_classifier.lightweight_cli import main_distillation


if __name__ == "__main__":
    sys.exit(main_distillation())
