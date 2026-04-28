"""CLI for the v1.1.0 multi-model comparison (Task 5).

Loads up to three checkpoints (DINO baseline, MobileNet baseline,
MobileNet distilled), runs each on the validation split, and writes
the comparison as both JSON (machine-readable) and Markdown
(human-readable). The library implementation lives in
:mod:`garment_classifier.compare`; this script is the thin CLI wrapper.

Usage::

    python scripts/compare_models.py \\
        --dino weights/checkpoint.pt \\
        --lightweight weights/checkpoint_lightweight.pt \\
        --distilled weights/checkpoint_distilled.pt \\
        --val-fraction 0.2 \\
        --latency-n 200 \\
        --output-json results/comparison.json \\
        --output-md results/comparison.md

Any subset of the three checkpoint flags may be omitted; missing
entries simply do not appear in the output table.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from garment_classifier import config
from garment_classifier.compare import (
    compare_models,
    write_comparison_json,
    write_comparison_markdown,
)
from garment_classifier.dataset import FashionDataset, train_val_split


logger = logging.getLogger("compare-models")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compare-models",
        description=(
            "Side-by-side accuracy / size / latency comparison of the "
            "DINO baseline, lightweight baseline, and distilled "
            "lightweight models."
        ),
    )
    parser.add_argument(
        "--dino", type=Path, default=None,
        help="Path to a v1.0.0 DINOv2+LoRA checkpoint.",
    )
    parser.add_argument(
        "--lightweight", type=Path, default=None,
        help="Path to a v1.1.0 MobileNet baseline checkpoint.",
    )
    parser.add_argument(
        "--distilled", type=Path, default=None,
        help="Path to a v1.1.0 distilled MobileNet checkpoint.",
    )
    parser.add_argument(
        "--styles-csv", type=Path, default=config.STYLES_CSV,
    )
    parser.add_argument(
        "--images-dir", type=Path, default=config.IMAGES_DIR,
    )
    parser.add_argument(
        "--train-fraction", type=float, default=config.TRAIN_VAL_SPLIT,
        help=(
            "Train/val split fraction. Must match the value used at "
            "training time so val samples are unseen by all models."
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=config.RANDOM_SEED,
    )
    parser.add_argument(
        "--latency-n", type=int, default=200,
        help="Number of single-image samples for latency stats.",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
    )
    parser.add_argument(
        "--output-json", type=Path, default=config.COMPARISON_JSON_PATH,
    )
    parser.add_argument(
        "--output-md", type=Path, default=config.COMPARISON_MD_PATH,
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config.set_seed(args.seed)

    entries: List[Tuple[str, Path, str]] = []
    if args.dino is not None:
        entries.append(("DINO", args.dino, "dino"))
    if args.lightweight is not None:
        entries.append(("MobileNet", args.lightweight, "lightweight"))
    if args.distilled is not None:
        entries.append(("MobileNet+KD", args.distilled, "lightweight"))

    if not entries:
        raise SystemExit(
            "Provide at least one of --dino / --lightweight / --distilled."
        )

    # Reuse the same stratified split FashionDataset produces by
    # default. The seed must match training time so the val half is
    # unseen by all three models.
    dataset = FashionDataset(
        styles_csv=args.styles_csv,
        images_dir=args.images_dir,
        use_cache=not args.no_cache,
    )
    _, val_dataset = train_val_split(
        dataset, train_fraction=args.train_fraction, seed=args.seed
    )
    logger.info(
        "Validation split: %d samples (counts=%s)",
        len(val_dataset),
        val_dataset.class_counts,
    )

    # Build per-image latency probe paths from the validation split's
    # underlying image ids when available. Falling back to the
    # synthetic-image path inside compare_models is harmless.
    sample_image_paths: Optional[List[Path]] = None
    samples = getattr(val_dataset, "_samples", None)
    images_dir_attr = getattr(val_dataset, "_images_dir", None)
    if samples is not None and images_dir_attr is not None:
        sample_image_paths = [
            Path(images_dir_attr) / f"{image_id}.jpg"
            for image_id, _ in samples[: args.latency_n]
        ]

    results = compare_models(
        entries=entries,
        val_dataset=val_dataset,
        sample_image_paths=sample_image_paths,
        latency_n=args.latency_n,
    )

    write_comparison_json(results, args.output_json)
    write_comparison_markdown(results, args.output_md)
    logger.info(
        "Wrote comparison to %s and %s",
        args.output_json,
        args.output_md,
    )

    # Echo the table to stdout for at-a-glance review without
    # opening the markdown file.
    for r in results:
        print(
            f"{r.name:18s}  acc={r.accuracy:.4f}  f1={r.f1_macro:.4f}  "
            f"size={r.size_mb:7.2f} MB  "
            f"latency_mean={r.latency_ms_mean:7.2f} ms  "
            f"p95={r.latency_ms_p95:7.2f} ms"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
