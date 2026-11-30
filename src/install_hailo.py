from pathlib import Path

from immich_ml.hailo_models import validate_assets

validate_assets()
pipeline = Path("/usr/src/immich_ml/pipeline.py")
source = pipeline.read_text()
for module, original, replacement in (
    ("clip.visual", "OpenClipVisualEncoder", "HailoVisualEncoder"),
    ("facial_recognition.detection", "FaceDetector", "HailoFaceDetector"),
    ("facial_recognition.recognition", "FaceRecognizer", "HailoFaceRecognizer"),
    ("ocr.detection", "TextDetector", "HailoTextDetector"),
    ("ocr.recognition", "TextRecognizer", "HailoTextRecognizer"),
):
    hook = f"from .models.{module} import {original}"
    if source.count(hook) != 1:
        raise RuntimeError(f"Immich pipeline hook changed: {hook}")
    source = source.replace(hook, f"from .hailo_models import {replacement} as {original}")
pipeline.write_text(source)
