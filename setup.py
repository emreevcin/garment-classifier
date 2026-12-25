"""Packaging definition for the ``garment_classifier`` library.

This file makes the project pip-installable as an editable package
(``pip install -e .``) and exposes a console entry point for launching
training runs.

The library is intentionally offline-first: dependencies listed below cover
the entire training and inference pipeline so that, once installed, no
runtime downloads are required from PyPI either.
"""

from setuptools import find_packages, setup


setup(
    name="garment_classifier",
    version="1.1.0",
    description=(
        "Offline-first, research-grade garment classifier "
        "(DINOv2 + LoRA, Tops vs Bottoms)."
    ),
    long_description=(
        "A local-first PyTorch library that fine-tunes "
        "facebook/dinov2-large with LoRA adapters for binary garment "
        "classification (Topwear vs Bottomwear). All weights are loaded "
        "from ./weights/ and no network access is performed at runtime."
    ),
    long_description_content_type="text/plain",
    author="Emre Evcin",
    url="https://github.com/emreevcin/garment-classifier",
    license="MIT",
    python_requires=">=3.9",
    # ``scripts/`` is intentionally NOT a Python package — it holds optional
    # convenience wrappers, not import targets. Only ``garment_classifier``
    # itself ships as an importable package.
    packages=find_packages(exclude=("scripts", "scripts.*", "tests", "tests.*")),
    include_package_data=True,
    install_requires=[
        "torch>=2.1",
        "torchvision>=0.16",
        "transformers>=4.40",
        "peft>=0.10",
        "safetensors>=0.4",
        "pandas>=2.0",
        "numpy>=1.24",
        "Pillow>=10.0",
        "scikit-learn>=1.3",
        "tqdm>=4.66",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
        ],
    },
    entry_points={
        "console_scripts": [
            # Entry point lives inside the package itself, not in ``scripts/``,
            # because ``scripts/`` is not importable.
            "garment-train=garment_classifier.cli:main",
            # v1.1.0 additions: MobileNet baseline + KD training. v1.0.0
            # entry point above is preserved bit-for-bit for backward
            # compatibility.
            "garment-train-lightweight=garment_classifier.lightweight_cli:main_lightweight",
            "garment-train-distillation=garment_classifier.lightweight_cli:main_distillation",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
