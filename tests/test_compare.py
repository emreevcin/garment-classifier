"""Tests for :mod:`garment_classifier.compare`.

These tests focus on the parts that are testable without real
trained checkpoints: the `_percentile` helper, the JSON / Markdown
writers, and the ``ModelComparison`` dataclass schema.

End-to-end coverage of ``compare_models`` requires real checkpoints
(both DINO and MobileNet) and is exercised manually via
``scripts/compare_models.py`` at release time.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from garment_classifier.compare import (
    ModelComparison,
    _percentile,
    compare_models,
    write_comparison_json,
    write_comparison_markdown,
)


# ---------------------------------------------------------------------------
# _percentile
# ---------------------------------------------------------------------------


def test_percentile_basic_cases() -> None:
    assert _percentile([1.0], 50) == 1.0
    # Linear interpolation matches numpy's default for evenly-spaced data.
    assert _percentile([1.0, 2.0, 3.0, 4.0, 5.0], 0) == 1.0
    assert _percentile([1.0, 2.0, 3.0, 4.0, 5.0], 100) == 5.0
    assert _percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == 3.0


def test_percentile_empty_returns_nan() -> None:
    import math
    assert math.isnan(_percentile([], 50))


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------


def _make_result(name: str = "model") -> ModelComparison:
    return ModelComparison(
        name=name,
        kind="lightweight",
        checkpoint_path="/tmp/ck.pt",
        accuracy=0.95,
        f1_macro=0.94,
        f1_per_class={"top": 0.95, "bottom": 0.93},
        size_mb=10.5,
        latency_ms_mean=12.3,
        latency_ms_p50=11.0,
        latency_ms_p95=18.0,
        latency_n=200,
    )


def test_write_comparison_json_schema(tmp_path: Path) -> None:
    out = tmp_path / "comparison.json"
    write_comparison_json([_make_result("A"), _make_result("B")], out)
    payload = json.loads(out.read_text())
    assert isinstance(payload, list)
    assert len(payload) == 2
    expected_keys = {
        "name", "kind", "checkpoint_path", "accuracy", "f1_macro",
        "f1_per_class", "size_mb", "latency_ms_mean", "latency_ms_p50",
        "latency_ms_p95", "latency_n",
    }
    for entry in payload:
        assert set(entry.keys()) == expected_keys


def test_write_comparison_markdown_renders_table(tmp_path: Path) -> None:
    out = tmp_path / "comparison.md"
    write_comparison_markdown([_make_result("DINO")], out)
    text = out.read_text()
    assert "# Model Comparison" in text
    assert "| Model |" in text
    assert "DINO" in text
    # Numbers should render with the documented precision.
    assert "0.9500" in text  # accuracy
    assert "10.50" in text   # size_mb


def test_compare_models_rejects_empty_entries() -> None:
    with pytest.raises(ValueError, match="at least one"):
        compare_models(entries=[], val_dataset=None)  # type: ignore[arg-type]


def test_compare_models_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="kind"):
        compare_models(
            entries=[("X", Path("/tmp/x.pt"), "bogus")],
            val_dataset=None,  # type: ignore[arg-type]
        )
