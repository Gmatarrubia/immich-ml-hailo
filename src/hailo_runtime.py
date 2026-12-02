from __future__ import annotations

import atexit
import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from immich_ml.config import log, settings
from immich_ml.schemas import Shape

ASSETS = Path("/opt/hailo")
TIMEOUT_MS = 15_000
_lock = Lock()
_resources = ExitStack()
_device = None
_sessions = {}
atexit.register(_resources.close)


@dataclass(frozen=True)
class Spec:
    name: str
    input_shape: tuple[int, int, int]
    outputs: tuple[tuple[str, tuple[int, ...], str], ...]
    shape: Shape = Shape(1)

    @property
    def path(self):
        return ASSETS / f"{self.name}.hef"

    def inspect(self):
        from hailo_platform import HEF, FormatOrder, FormatType

        hef = HEF(str(self.path))
        inputs = hef.get_input_vstream_infos()
        outputs = {stream.name: stream for stream in hef.get_output_vstream_infos()}
        expected = tuple((f"{self.name}/{name}", shape, order) for name, shape, order in self.outputs)
        if (
            len(inputs) != 1
            or tuple(inputs[0].shape) != self.input_shape
            or inputs[0].format.order != FormatOrder.NHWC
            or inputs[0].format.type != FormatType.UINT8
            or set(outputs) != {name for name, _, _ in expected}
        ):
            raise RuntimeError(f"Unexpected Hailo streams in {self.path}")
        for name, shape, order in expected:
            stream = outputs[name]
            if tuple(stream.shape) != shape or stream.format.order != getattr(FormatOrder, order):
                raise RuntimeError(f"Unexpected output tensor layout for {name}")
        return inputs[0].name, expected


@dataclass(frozen=True)
class Node:
    name: str
    shape: tuple[int, ...]


class HailoSession:
    batches = (1,)
    normalizes_input = True

    def __init__(self, spec, device):
        from hailo_platform import FormatOrder, FormatType

        self.spec = spec
        self.shapes = (spec.shape,)
        self.input_name, self.outputs = spec.inspect()
        model = device.create_infer_model(str(spec.path))
        model.set_batch_size(1)
        model.input(self.input_name).set_format_type(FormatType.UINT8)
        for name, _, order in self.outputs:
            stream = model.output(name)
            stream.set_format_type(FormatType.FLOAT32)
            if order == "FCR":
                stream.set_format_order(FormatOrder.NHWC)
        self.configured = _resources.enter_context(model.configure())

    def for_shape(self, shape):
        if shape not in self.shapes:
            raise ValueError(f"Unsupported Hailo shape for {self.spec.name}: {shape}")
        return self

    def warm(self):
        self.run(None, {"image": np.zeros((1, *self.spec.input_shape), dtype=np.uint8)})

    def get_inputs(self):
        return (Node("image", (1, *self.spec.input_shape)),)

    def get_outputs(self):
        return tuple(Node(name, (1, *shape)) for name, shape, _ in self.outputs)

    def get_metadata(self):
        return {"backend": "hailo"}

    def run(self, output_names, input_feed, run_options=None):
        image = input_feed["image"]
        expected_shape = (1, *self.spec.input_shape)
        if image.shape != expected_shape or image.dtype != np.uint8:
            raise ValueError(f"Expected a uint8 input of shape {expected_shape} for {self.spec.name}")
        frame = np.require(image[0], requirements=("C", "W"))
        buffers = {name: np.empty(shape, dtype=np.float32) for name, shape, _ in self.outputs}
        with _lock:
            self.configured.wait_for_async_ready(TIMEOUT_MS)
            bindings = self.configured.create_bindings(input_buffers={self.input_name: frame}, output_buffers=buffers)
            self.configured.run([bindings], TIMEOUT_MS)
        if not all(np.isfinite(buffer).all() for buffer in buffers.values()):
            raise RuntimeError(f"Non-finite Hailo output from {self.spec.name}")
        log.debug("Ran Hailo inference: %s", self.spec.name)
        return self.format_outputs([buffers[name][None] for name in (buffers if output_names is None else output_names)])

    def format_outputs(self, outputs):
        return outputs


class HailoModelMixin:
    hailo_opt_in = None
    session_type = HailoSession

    @property
    def _use_hailo(self):
        return (
            os.getenv("IMMICH_HAILO_ENABLED", "1") == "1"
            and (self.hailo_opt_in is None or os.getenv(self.hailo_opt_in) == "1")
            and self.model_name in self.hailo_models
            and settings.model_organization == "immich-app"
        )

    def download(self):
        if not self._use_hailo:
            super().download()

    def _make_session(self):
        if not self._use_hailo:
            return super()._make_session()
        from hailo_platform import HailoSchedulingAlgorithm, VDevice

        global _device
        spec = self.hailo_spec
        with _lock:
            if spec not in _sessions:
                try:
                    if _device is None:
                        params = VDevice.create_params()
                        params.group_id = os.getenv("HAILO_VDEVICE_GROUP_ID", "SHARED")
                        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
                        _device = _resources.enter_context(VDevice(params))
                    _sessions[spec] = self.session_type(spec, _device)
                except Exception as error:
                    raise RuntimeError(
                        f"Cannot initialize {spec.name}; verify Hailo device passthrough and HailoRT"
                    ) from error
                log.info("Using Hailo for %s (%s)", self.model_name, spec.name)
            return _sessions[spec]
