"""garment_classifier — production inference for garment classification.

Classifies isolated garment images as ``"top"`` (Topwear) or ``"bottom"``
(Bottomwear) using a MobileNetV3-Small model (~10 MB checkpoint).

Usage::

    from garment_classifier import LightweightInference
    from PIL import Image

    infer = LightweightInference("weights/checkpoint_lightweight.pt")
    result = infer.predict(Image.open("shirt.jpg"))
    # {"label": "top", "confidence": 0.9997}

NumPy arrays are also accepted::

    import numpy as np
    result = infer.predict(np.zeros((224, 224, 3), dtype=np.uint8))
"""

from garment_classifier.lightweight_api import LightweightInference
from garment_classifier.lightweight_model import LightweightModel

__all__ = ["LightweightInference", "LightweightModel"]
__version__ = "1.2.0"
