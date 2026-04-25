"""Convenience wrapper that delegates entirely to :mod:`garment_classifier.cli`.

This script exists for one reason only: to let users invoke training
via ``python scripts/run_training.py`` without first installing the
package. **There is no orchestration logic here**; if you find
yourself wanting to add some, add it to ``garment_classifier/cli.py``
instead.

Execution contract (kept identical to ``garment_classifier.cli``):

* Calls :func:`garment_classifier.cli.main` with no arguments so
  ``argparse`` reads ``sys.argv`` directly.
* Translates the ``int`` exit code returned by ``main`` into a
  process exit via ``sys.exit``.
* Adds zero behavior on top of that.

This way the three supported entry points
(``garment-train`` console script, ``python -m garment_classifier.cli``,
and this wrapper) all share a single source of truth for execution.
"""

from __future__ import annotations

import sys

from garment_classifier.cli import main


if __name__ == "__main__":
    sys.exit(main())
