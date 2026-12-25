"""Packaging definition for the garment_classifier production library."""

from setuptools import find_packages, setup


setup(
    name="garment_classifier",
    version="1.2.0",
    description=(
        "Production-ready garment classifier — MobileNetV3-Small, "
        "offline inference, Tops vs Bottoms."
    ),
    long_description=(
        "A minimal, pip-installable inference library that classifies "
        "garment images as Topwear or Bottomwear using a locally-stored "
        "MobileNetV3-Small checkpoint. No network access at runtime."
    ),
    long_description_content_type="text/plain",
    author="Emre Evcin",
    url="https://github.com/emreevcin/garment-classifier",
    license="MIT",
    python_requires=">=3.9",
    packages=find_packages(exclude=("scripts", "scripts.*", "tests", "tests.*")),
    include_package_data=True,
    install_requires=[
        "torch>=2.1",
        "torchvision>=0.16",
        "numpy>=1.24",
        "Pillow>=10.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
        ],
    },
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
