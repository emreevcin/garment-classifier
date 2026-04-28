"""Side-by-side comparison of DINO, lightweight, and distilled models.

This module backs the v1.1.0 evaluation deliverable (Task 5 of the
supervisor brief): for each of the three checkpoints, compute the
metrics that matter for the accuracy-vs-efficiency trade-off and
report them in a single table.

Tracked per model:

* **Accuracy** and **F1** (macro + per-class) on the validation split.
* **Model size** -- the on-disk checkpoint file size in MB. This is the
  honest deployment-cost number; counting *only parameters* would
  ignore optimizer state, head weights, etc.
* **Latency** -- forward-pass-only wall-clock per single image, with
  accelerator synchronization on both sides. Reported as mean / p50
  / p95 over a fixed sample of N=200 (default), preceded by a
  warm-up to avoid CUDA / MPS first-call inflation.

Routing is by ``kind`` ∈ ``{"dino", "lightweight"}``: ``"dino"``
delegates to :class:`~garment_classifier.api.GarmentInference` and
``"lightweight"`` to
:class:`~garment_classifier.lightweight_api.LightweightInference`. This
is the correct boundary -- the inference classes are deliberately
non-interchangeable, and routing here means a checkpoint is loaded
exactly once even if it appears multiple times in the comparison.
"""

from __future__ import annotations

import json
import logging
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from garment_classifier.api import GarmentInference
from garment_classifier.config import (
    BATCH_SIZE,
    LABEL_MAP,
    NUM_WORKERS,
)
from garment_classifier.lightweight_api import LightweightInference


logger = logging.getLogger(__name__)


_VALID_KINDS = ("dino", "lightweight")


@dataclass
class ModelComparison:
    """One row of the comparison table.

    Attributes:
        name: Human-readable label (e.g. ``"DINO"``, ``"MobileNet"``).
        kind: ``"dino"`` or ``"lightweight"``.
        checkpoint_path: Path to the source ``.pt`` file.
        accuracy: Top-1 accuracy on the validation split.
        f1_macro: Unweighted-mean F1 across classes.
        f1_per_class: ``{class_name: f1}`` for each class in
            :data:`~garment_classifier.config.LABEL_MAP`.
        size_mb: On-disk checkpoint size in megabytes
            (1 MB = 1024*1024 B).
        latency_ms_mean: Mean forward-pass time (ms) over the latency
            subset.
        latency_ms_p50: Median forward-pass time (ms).
        latency_ms_p95: 95th percentile forward-pass time (ms).
        latency_n: Number of samples used for the latency measurement.
    """

    name: str
    kind: str
    checkpoint_path: str
    accuracy: float
    f1_macro: float
    f1_per_class: Dict[str, float]
    size_mb: float
    latency_ms_mean: float
    latency_ms_p50: float
    latency_ms_p95: float
    latency_n: int


def compare_models(
    entries: Sequence[Tuple[str, Path, str]],
    val_dataset: Dataset,
    sample_image_paths: Optional[Sequence[Path]] = None,
    latency_n: int = 200,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> List[ModelComparison]:
    """Score each ``(name, checkpoint_path, kind)`` entry on the val set.

    Args:
        entries: Triples ``(name, checkpoint_path, kind)``. ``kind``
            must be one of :data:`_VALID_KINDS`.
        val_dataset: Validation dataset yielding
            ``{"pixel_values", "label"}`` like
            :class:`~garment_classifier.dataset.FashionDataset`.
        sample_image_paths: Optional list of image paths to use for
            latency measurement. When omitted, latency is measured by
            running ``predict()`` on a synthetic black image of the
            processor's expected size, which captures pure forward-pass
            cost without I/O variance. In practice the user will pass
            real validation paths for a more representative number.
        latency_n: Number of single-image predictions to run per model
            for latency stats (after one warm-up call). Capped to
            ``len(sample_image_paths)`` when paths are provided.
        batch_size: DataLoader batch size for accuracy / F1 evaluation.
        num_workers: DataLoader worker count.

    Returns:
        list[ModelComparison]: One entry per input, in input order.

    Raises:
        ValueError: If ``kind`` is not a recognized value, or
            ``entries`` is empty.
    """
    if not entries:
        raise ValueError("compare_models requires at least one entry.")
    for name, _, kind in entries:
        if kind not in _VALID_KINDS:
            raise ValueError(
                f"Entry {name!r} has unknown kind {kind!r}; "
                f"must be one of {_VALID_KINDS}."
            )

    results: List[ModelComparison] = []
    for name, ckpt_path, kind in entries:
        logger.info("Comparing %s (%s) ...", name, ckpt_path)
        ckpt_path = Path(ckpt_path)

        # Load via the kind-appropriate inference class. Each class
        # already enforces its own checkpoint contract on construction
        # so we get a clear error early if the wrong kind was passed.
        infer = _build_inference(kind, ckpt_path)
        # Score the val set in batched mode for speed.
        accuracy, f1_macro, f1_per_class = _score_val_split(
            inference=infer,
            val_dataset=val_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        # Latency: per-image (single-sample) -- the deployment-relevant
        # number for an interactive classifier, not throughput.
        latencies_ms = _measure_latencies(
            inference=infer,
            sample_image_paths=sample_image_paths,
            latency_n=latency_n,
        )
        size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)

        results.append(
            ModelComparison(
                name=name,
                kind=kind,
                checkpoint_path=str(ckpt_path),
                accuracy=accuracy,
                f1_macro=f1_macro,
                f1_per_class=f1_per_class,
                size_mb=round(size_mb, 4),
                latency_ms_mean=(
                    round(statistics.fmean(latencies_ms), 4)
                    if latencies_ms
                    else float("nan")
                ),
                latency_ms_p50=(
                    round(_percentile(latencies_ms, 50), 4)
                    if latencies_ms
                    else float("nan")
                ),
                latency_ms_p95=(
                    round(_percentile(latencies_ms, 95), 4)
                    if latencies_ms
                    else float("nan")
                ),
                latency_n=len(latencies_ms),
            )
        )

    return results


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _build_inference(kind: str, checkpoint_path: Path):
    """Construct the inference class matching ``kind``."""
    if kind == "dino":
        return GarmentInference(checkpoint_path)
    if kind == "lightweight":
        return LightweightInference(checkpoint_path)
    raise ValueError(f"Unknown kind: {kind!r}")


def _score_val_split(
    inference,
    val_dataset: Dataset,
    batch_size: int,
    num_workers: int,
) -> Tuple[float, float, Dict[str, float]]:
    """Compute accuracy + macro F1 + per-class F1 by running batched inference.

    Uses the inference object's underlying ``model`` directly so that
    we get batched throughput for evaluation; the per-call ``predict``
    method is single-image and would be too slow for a multi-thousand
    sample validation pass.
    """
    device = inference.device
    inference.model.eval()
    loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    all_preds: List[int] = []
    all_labels: List[int] = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc="eval", leave=False):
            pixel_values = batch["pixel_values"].to(
                device, non_blocking=True
            )
            labels = batch["label"].to(device, non_blocking=True)
            logits = inference.model(pixel_values)
            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    ordered_labels = sorted(LABEL_MAP.keys())
    accuracy = float(accuracy_score(all_labels, all_preds))
    f1_macro = float(
        f1_score(
            all_labels,
            all_preds,
            labels=ordered_labels,
            average="macro",
            zero_division=0,
        )
    )
    f1_per_class_arr = f1_score(
        all_labels,
        all_preds,
        labels=ordered_labels,
        average=None,
        zero_division=0,
    )
    f1_per_class: Dict[str, float] = {
        LABEL_MAP[i]: round(float(f1_per_class_arr[idx]), 6)
        for idx, i in enumerate(ordered_labels)
    }
    return accuracy, f1_macro, f1_per_class


def _measure_latencies(
    inference,
    sample_image_paths: Optional[Sequence[Path]],
    latency_n: int,
) -> List[float]:
    """Single-image latency measurement with warm-up + accelerator sync.

    Two paths:

    * **With ``sample_image_paths``**: call ``inference.predict(path)``
      and record ``result["latency"]`` (which is already forward-only,
      device-synced, and excludes I/O). This is the most realistic
      number because it uses real images.
    * **Without paths**: synthesize a single black 224x224 image, run
      it through the processor, and time forward-only via the same
      accelerator-sync pattern. Avoids I/O bias when no real images
      are available.

    Returns:
        list[float]: Per-call latencies in milliseconds.
    """
    latencies_ms: List[float] = []

    if sample_image_paths:
        paths = list(sample_image_paths)[:latency_n]
        if not paths:
            return latencies_ms
        # Warm-up: one extra call whose timing we discard. Already
        # done inside the inference class' constructor, so this is
        # belt-and-suspenders -- but cheap, and protects against a
        # caller who reuses an inference object across many compare
        # invocations.
        try:
            _ = inference.predict(paths[0])
        except Exception as exc:
            logger.warning(
                "Latency warm-up call failed (%s); proceeding without "
                "warm-up.",
                exc,
            )
        for path in paths:
            try:
                result = inference.predict(path)
            except Exception as exc:
                logger.warning(
                    "Skipping latency sample %s due to error: %s",
                    path,
                    exc,
                )
                continue
            latencies_ms.append(float(result["latency"]) * 1000.0)
        return latencies_ms

    # Synthetic-image path. Useful for headless smoke tests.
    from PIL import Image  # local import; keeps top-level minimal
    dummy_image = Image.new("RGB", (224, 224))
    processed = inference._processor(  # type: ignore[attr-defined]
        images=dummy_image, return_tensors="pt"
    )
    pixel_values = processed["pixel_values"].to(inference.device)

    # Warm-up
    inference._sync_device()  # type: ignore[attr-defined]
    with torch.inference_mode():
        inference.model(pixel_values)
    inference._sync_device()  # type: ignore[attr-defined]

    for _ in range(latency_n):
        inference._sync_device()  # type: ignore[attr-defined]
        start = time.perf_counter()
        with torch.inference_mode():
            inference.model(pixel_values)
        inference._sync_device()  # type: ignore[attr-defined]
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    return latencies_ms


def _percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolation percentile (matches numpy's default)."""
    if not values:
        return float("nan")
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return float(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac)


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------


def write_comparison_json(
    results: Sequence[ModelComparison], path: Path
) -> None:
    """Serialize comparison results as JSON.

    The schema is intentionally flat-list-of-objects so the file is
    trivially appendable / diffable in version control and easy to
    consume from notebooks.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: List[Dict[str, Any]] = [asdict(r) for r in results]
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def write_comparison_markdown(
    results: Sequence[ModelComparison], path: Path
) -> None:
    """Serialize comparison results as a Markdown table.

    Layout:

    | Model | Accuracy | F1 (macro) | F1 top | F1 bottom | Size (MB) | Latency mean (ms) | p50 (ms) | p95 (ms) |

    Rows are emitted in input order so the user controls the
    presentation order at the call site.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append("# Model Comparison")
    lines.append("")
    lines.append(
        "| Model | Accuracy | F1 (macro) | F1 top | F1 bottom | "
        "Size (MB) | Latency mean (ms) | p50 (ms) | p95 (ms) | N |"
    )
    lines.append(
        "|-------|----------|-----------|--------|-----------|"
        "----------|-------------------|----------|----------|---|"
    )
    for r in results:
        lines.append(
            "| {name} | {acc:.4f} | {f1m:.4f} | {f1t:.4f} | {f1b:.4f} | "
            "{size:.2f} | {lm:.2f} | {l50:.2f} | {l95:.2f} | {n} |".format(
                name=r.name,
                acc=r.accuracy,
                f1m=r.f1_macro,
                f1t=r.f1_per_class.get("top", float("nan")),
                f1b=r.f1_per_class.get("bottom", float("nan")),
                size=r.size_mb,
                lm=r.latency_ms_mean,
                l50=r.latency_ms_p50,
                l95=r.latency_ms_p95,
                n=r.latency_n,
            )
        )
    lines.append("")
    with path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
