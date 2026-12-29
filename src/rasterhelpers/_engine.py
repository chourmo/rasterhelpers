"""How the models are computed: onnxruntime, or PyTorch."""

from collections import deque
from concurrent.futures import Future
from pathlib import Path
from threading import Lock

import numpy as np

# used when they are available, the fastest first; the processor works everywhere
_PROVIDERS = [
    ("CUDAExecutionProvider", {}),
    # the default format of CoreML computes a part of the model on the processor, and
    # the neural engine was slower than the GPU
    (
        "CoreMLExecutionProvider",
        {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"},
    ),
    ("CPUExecutionProvider", {}),
]
# largest number of images computed together: more was hardly faster
_BATCH = 8


def _check_shape(path: str, shape: tuple) -> None:
    """A model takes one input, (images, bands, rows, columns)."""
    if len(shape) != 4:
        raise ValueError(
            f"{Path(path).name} does not take a single image of shape "
            f"(1, bands, rows, columns), but {shape}"
        )


class OnnxEngine:
    """A model of an ONNX file. ``shape`` has the sizes of its input, not a number for
    those which are free, and ``dtype`` its type of pixels."""

    def __init__(self, path: str, providers: list | None) -> None:
        try:
            import onnxruntime
        except ImportError as error:
            raise ImportError(
                "the models need onnxruntime: pixi add onnxruntime"
            ) from error
        if providers is None:
            known = onnxruntime.get_available_providers()
            providers = [p for p in _PROVIDERS if p[0] in known]
        options = onnxruntime.SessionOptions()
        # errors only: a warning is written for each part left to the processor
        options.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(
            path, sess_options=options, providers=providers
        )
        puts = self.session.get_inputs()
        self.shape = tuple(puts[0].shape) if len(puts) == 1 else ()
        _check_shape(path, self.shape)
        kind = puts[0].type.removeprefix("tensor(").removesuffix(")")
        self.dtype = {"float": "float32", "float16": "float16"}.get(kind, kind)
        self._name = puts[0].name

    def __repr__(self) -> str:
        return f"OnnxEngine({self.session.get_providers()})"

    def run(self, pixels: np.ndarray) -> np.ndarray:
        """First output for an image (bands, rows, columns)."""
        return self.session.run(None, {self._name: pixels[None]})[0][0]


class TorchEngine:
    """A model of a file of ``torch.export.save``, as OnnxEngine.

    The images asked by several threads are computed together, when the model takes
    any number of them: a graphics card is faster this way.
    """

    def __init__(self, path: str, device: str | None) -> None:
        try:
            import torch
            from torch.export.passes import move_to_device_pass
        except ImportError as error:
            raise ImportError(
                "the .pt2 models need PyTorch: pixi add pytorch"
            ) from error
        if device is None:
            device = "cpu"
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
        program = torch.export.load(path)
        names = set(program.graph_signature.user_inputs)
        puts = [
            node.meta["val"]
            for node in program.graph.nodes
            if node.op == "placeholder" and node.name in names
        ]
        shape = tuple(puts[0].shape) if len(puts) == 1 else ()
        self.shape = tuple(n if type(n) is int else str(n) for n in shape)
        _check_shape(path, self.shape)
        if isinstance(self.shape[0], int) and self.shape[0] != 1:
            raise ValueError(
                f"{Path(path).name} needs {self.shape[0]} images at once: export it "
                "with one image, or any number of them"
            )
        self.dtype = str(puts[0].dtype).removeprefix("torch.")
        self.device = device
        self.session = move_to_device_pass(program, device).module()
        self._torch = torch
        self._size = 1 if self.shape[0] == 1 else _BATCH
        self._lock = Lock()
        self._waiting: deque[tuple[np.ndarray, Future]] = deque()

    def __repr__(self) -> str:
        return f"TorchEngine({self.device!r})"

    def run(self, pixels: np.ndarray) -> np.ndarray:
        """First output for an image (bands, rows, columns)."""
        mine: Future = Future()
        self._waiting.append((pixels, mine))
        # a thread computes the images of those which wait for the lock
        while not mine.done():
            with self._lock:
                if not mine.done():
                    self._run_waiting()
        return mine.result()

    def _run_waiting(self) -> None:
        count = min(self._size, len(self._waiting))
        images, futures = zip(
            *[self._waiting.popleft() for _ in range(count)], strict=True
        )
        try:
            with self._torch.inference_mode():
                put = self._torch.from_numpy(np.stack(images)).to(self.device)
                out = self.session(put)
                if isinstance(out, tuple | list):
                    out = out[0]
                elif isinstance(out, dict):
                    out = next(iter(out.values()))
                found = out.cpu().numpy()
        except Exception as error:
            for future in futures:
                future.set_exception(error)
            return
        for future, scores in zip(futures, found, strict=True):
            future.set_result(scores)
