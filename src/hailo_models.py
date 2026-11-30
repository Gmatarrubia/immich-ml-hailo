from functools import cached_property, lru_cache

import numpy as np

from immich_ml.models.clip.visual import OpenClipVisualEncoder
from immich_ml.models.facial_recognition.detection import DET_SIZE, FaceDetector
from immich_ml.models.facial_recognition.recognition import ALIGNED_SIZE, FaceRecognizer
from immich_ml.models.ocr.ctc import kept, probabilities
from immich_ml.models.ocr.detection import TextDetector
from immich_ml.models.ocr.recognition import REC_HEIGHT, TextRecognizer
from immich_ml.schemas import Shape

from . import hailo_runtime
from .hailo_runtime import HailoModelMixin, HailoSession, Spec

CLIP = Spec("clip_vit_b_32_image_encoder", (224, 224, 3), (("conv50", (1, 1, 512), "NHWC"),))
SCRFD = Spec(
    "scrfd_10g",
    (640, 640, 3),
    tuple(
        (name, (grid, grid, channels), "NHWC")
        for channels, names in ((2, ("conv41", "conv49", "conv56")),
                                (8, ("conv42", "conv50", "conv57")),
                                (20, ("conv43", "conv51", "conv58")))
        for grid, name in zip((80, 40, 20), names)
    ),
    Shape(1, height=640, width=640),
)
ARCFACE = Spec("arcface_r50", (112, 112, 3), (("fc1", (512,), "NC"),))
PADDLE_DET = Spec(
    "paddle_ocr_v5_mobile_detection", (544, 960, 3),
    (("deconv2", (544, 960, 1), "NHWC"),), Shape(1, height=544, width=960),
)
PADDLE_REC = Spec(
    "paddle_ocr_v5_mobile_recognition", (48, 320, 3),
    (("ew_mult_softmax3", (1, 40, 18385), "FCR"),), Shape(1, width=320),
)
OCR_MODELS = ("PP-OCRv5_mobile", "CH__PP-OCRv5_mobile")


class EmbeddingSession(HailoSession):
    def format_outputs(self, outputs):
        embedding = outputs[0].reshape(1, 512)
        if not np.any(embedding):
            raise RuntimeError(f"Empty embedding from {self.spec.name}")
        return [embedding]


class ScrfdSession(HailoSession):
    def format_outputs(self, outputs):
        return [head.reshape(1, 1, -1, head.shape[-1] // 2) for head in outputs]


class TextDetectionSession(HailoSession):
    def format_outputs(self, outputs):
        return [outputs[0][..., 0]]


class TextRecognitionSession(HailoSession):
    def format_outputs(self, outputs):
        return [outputs[0][:, 0]]


@lru_cache(maxsize=1)
def paddle_characters():
    with np.load(hailo_runtime.ASSETS / "ppocrv5_char_dict.npz", allow_pickle=False) as dictionary:
        characters = dictionary["dictionary"]
    if characters.shape != (18382,) or characters.dtype.kind != "U":
        raise RuntimeError("Unexpected Hailo PP-OCRv5 dictionary")
    return characters.tolist()


def decode_paddle(outputs):
    indices, confidence = probabilities(outputs[0])
    characters = paddle_characters()
    valid = kept(indices) & (indices >= 2) & (indices < len(characters) + 2)
    scores = np.where(valid, confidence, 0).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    texts = ["".join(characters[index - 2] for index in row[mask]) for row, mask in zip(indices, valid)]
    return texts, scores.astype(np.float32)


class HailoVisualEncoder(HailoModelMixin, OpenClipVisualEncoder):
    hailo_spec = CLIP
    hailo_models = ("ViT-B-32__openai",)
    session_type = EmbeddingSession

    @cached_property
    def preprocess_cfg(self):
        if not self._use_hailo:
            return super().preprocess_cfg
        return {
            "size": list(CLIP.input_shape[:2]),
            "interpolation": "bicubic",
            "resize_mode": "shortest",
            "mean": [0.48145466, 0.4578275, 0.40821073],
            "std": [0.26862954, 0.26130258, 0.27577711],
        }


class HailoFaceDetector(HailoModelMixin, FaceDetector):
    hailo_spec = SCRFD
    hailo_models = ("buffalo_l",)
    hailo_opt_in = "IMMICH_HAILO_FACE"
    session_type = ScrfdSession


class HailoFaceRecognizer(HailoModelMixin, FaceRecognizer):
    hailo_spec = ARCFACE
    hailo_models = ("buffalo_l",)
    hailo_opt_in = "IMMICH_HAILO_FACE"
    session_type = EmbeddingSession


class HailoTextDetector(HailoModelMixin, TextDetector):
    hailo_spec = PADDLE_DET
    hailo_models = OCR_MODELS
    hailo_opt_in = "IMMICH_HAILO_OCR"
    session_type = TextDetectionSession


class HailoTextRecognizer(HailoModelMixin, TextRecognizer):
    hailo_spec = PADDLE_REC
    hailo_models = OCR_MODELS
    hailo_opt_in = "IMMICH_HAILO_OCR"
    session_type = TextRecognitionSession

    def _decoder(self, session):
        return decode_paddle if self._use_hailo else super()._decoder(session)


def validate_assets():
    assert (DET_SIZE, ALIGNED_SIZE, REC_HEIGHT) == (640, 112, 48), "Immich model geometry changed"
    for spec in (CLIP, SCRFD, ARCFACE, PADDLE_DET, PADDLE_REC):
        spec.inspect()
    paddle_characters()
