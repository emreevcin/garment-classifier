# garment_classifier

Production-ready garment classifier — MobileNetV3-Small, offline inference, Tops vs Bottoms.

## Install

```bash
pip install -e .
```

Download MobileNet weights once (requires network):

```bash
python scripts/download_assets.py
```

## Load model

```python
from garment_classifier import LightweightInference

infer = LightweightInference("weights/checkpoint_lightweight.pt")
```

The checkpoint must be produced by training on this library. The MobileNet backbone weights (`weights/mobilenet_v3_small/mobilenet_v3_small.pth`) are loaded automatically at construction time.

## Run inference

**PIL Image:**

```python
from PIL import Image

result = infer.predict(Image.open("shirt.jpg"))
# {"label": "top", "confidence": 0.9997}
```

**NumPy array** `(H, W, 3)` uint8:

```python
import numpy as np

arr = np.zeros((224, 224, 3), dtype=np.uint8)
result = infer.predict(arr)
# {"label": "top", "confidence": ...}
```

Output schema: `{"label": "top" | "bottom", "confidence": float}`.

## Requirements

- Python >= 3.9
- torch >= 2.1
- torchvision >= 0.16
- numpy >= 1.24
- Pillow >= 10.0
