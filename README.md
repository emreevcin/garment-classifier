# garment-classifier (`v1.2.0` — Production Inference Branch)

Slim, offline-only `MobileNetV3-Small` runtime for binary garment classification (`top` vs. `bottom`).

Training pipelines, `DINOv2-large + LoRA` research modules, knowledge distillation (`Hinton CE + T²·KL`), and the full benchmark harness live on the [`main`](https://github.com/emreevcin/garment-classifier/tree/main) branch. This branch strips `transformers`, `peft`, `pandas`, and `scikit-learn` so deployment images depend only on `torch`, `torchvision`, `numpy`, and `Pillow` (**99.75%** validation accuracy, **14× faster** forward pass, and **120× smaller** backbone than the 1.2 GB `DINOv2-large` teacher).

## Install & download weights (one-time)

```bash
git clone -b release/production-mobilenet https://github.com/emreevcin/garment-classifier.git
cd garment-classifier
pip install -e .

mkdir -p weights/mobilenet_v3_small
gh release download v1.2.0 -R emreevcin/garment-classifier --pattern checkpoint_lightweight.pt --dir weights/
gh release download v1.2.0 -R emreevcin/garment-classifier --pattern mobilenet_v3_small.pth --dir weights/mobilenet_v3_small/
```

After placing both files under `./weights/`, inference runs **100% offline** with zero runtime downloads.

## Run inference

```python
from PIL import Image
import numpy as np
from garment_classifier import LightweightInference

infer = LightweightInference("weights/checkpoint_lightweight.pt")

# Accepts a PIL.Image.Image
print(infer.predict(Image.open("shirt.jpg")))
# {"label": "top", "confidence": 0.9999}

# Or an in-memory (H, W, 3) uint8 NumPy array
arr = np.zeros((224, 224, 3), dtype=np.uint8)
print(infer.predict(arr))
# {"label": "top", "confidence": ...}
```

Output schema: `{"label": "top" | "bottom", "confidence": float}`. At initialization, `LightweightInference` verifies the checkpoint's saved `label_map` against `{0: "top", 1: "bottom"}` so mislabeled checkpoints raise immediately.

## Testing

```bash
pytest tests/ -q
```

Runs 8 deterministic CPU unit tests with no external dataset required.

## License

MIT — see [LICENSE](LICENSE).
