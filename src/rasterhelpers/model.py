"""Models in the ONNX format, applied to windows of a series."""

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Self

import numpy as np
import shapely

from .raster import Raster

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
# two boxes are the same object when they share this part of the smaller one
_SAME = 0.5
# an object can be seen at slightly different places in two windows, in pixels
_SHIFT = 2


@dataclass(frozen=True, eq=False, repr=False)
class Model:
    """A model in an ONNX file, and what is needed to use it.

    Used by ``RasterSeries.segment`` and ``RasterSeries.detect``. Needs the
    onnxruntime package. The file is opened at the first use.

    Parameters
    ----------
    path : str or pathlib.Path
        ONNX file, with an input of shape (1, bands, rows, columns).
    classes : list of str or None
        Name of each class, in the order of the model, None for a class which is not
        used.
    resolution : float
        Size of the pixels the model was trained on, in the unit of the CRS.
    mean, std : float or sequence of float, default 0 and 1
        The model gets ``(pixels - mean) / std``: a number, or a number by band. They
        are in the documentation of the model; many detectors need ``std=255``.
    size : int, optional
        Side of the images in pixels, when the file accepts several sizes.
    providers : list, optional
        How to compute, as in ``onnxruntime.InferenceSession``. By default the
        graphics card (CUDA, or CoreML on a Mac) when onnxruntime can use it, then the
        processor. It is not always faster: compare with
        ``["CPUExecutionProvider"]``.

    Examples
    --------
    >>> model = Model("cars.onnx", ["car"], resolution=0.1, std=255)
    >>> model
    Model('cars.onnx', classes=['car'], resolution=0.1)
    """

    path: str | Path
    classes: list[str | None]
    resolution: float
    mean: float | Sequence[float] = 0.0
    std: float | Sequence[float] = 1.0
    size: int | None = None
    providers: list | None = None

    def __post_init__(self) -> None:
        # the dataclass is frozen
        object.__setattr__(self, "path", str(self.path))
        object.__setattr__(self, "classes", list(self.classes))
        names = [name for name in self.classes if name is not None]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"classes are different names, not {self.classes}")
        if not self.resolution > 0:
            raise ValueError(f"resolution must be positive, not {self.resolution}")
        if not np.all(np.asarray(self.std) > 0):
            raise ValueError(f"std must be positive, not {self.std}")

    def __repr__(self) -> str:
        return (
            f"Model({Path(self.path).name!r}, classes={self.classes}, "
            f"resolution={self.resolution})"
        )

    def __getstate__(self) -> dict[str, Any]:
        # a session cannot be sent to another process
        return {k: v for k, v in self.__dict__.items() if k != "session"}

    @classmethod
    def from_json(cls, path: str | Path, providers: list | None = None) -> Self:
        """Read the description of a model, written by ``to_json``.

        Parameters
        ----------
        path : str or pathlib.Path
            JSON file.
        providers : list, optional
            See ``Model``; not in the file, since it depends on the computer.
        """
        path = Path(path)
        values = json.loads(path.read_text(encoding="utf-8"))
        file = os.path.normpath(path.parent / values.pop("path"))
        return cls(file, **values, providers=providers)

    def to_json(self, path: str | Path) -> None:
        """Write the description of the model: classes, resolution, mean, std, size
        and the path of the ONNX file, relative to the JSON file."""
        path = Path(path)
        file = Path(os.path.abspath(self.path))
        try:
            file = file.relative_to(path.parent.absolute(), walk_up=True)
        except ValueError:
            pass  # on another drive
        values = {
            "path": file.as_posix(),
            "classes": self.classes,
            "resolution": float(self.resolution),
            "mean": np.asarray(self.mean, dtype="float64").tolist(),
            "std": np.asarray(self.std, dtype="float64").tolist(),
            "size": self.size,
        }
        text = json.dumps(values, indent=2, ensure_ascii=False)
        path.write_text(text + "\n", encoding="utf-8")

    @cached_property
    def session(self):
        """The ``onnxruntime.InferenceSession``, opened at the first use."""
        try:
            import onnxruntime
        except ImportError as error:
            raise ImportError(
                "the models need onnxruntime: pixi add onnxruntime"
            ) from error
        providers = self.providers
        if providers is None:
            known = onnxruntime.get_available_providers()
            providers = [p for p in _PROVIDERS if p[0] in known]
        options = onnxruntime.SessionOptions()
        # errors only: a warning is written for each part left to the processor
        options.log_severity_level = 3
        session = onnxruntime.InferenceSession(
            self.path, sess_options=options, providers=providers
        )
        shape = session.get_inputs()[0].shape
        if len(session.get_inputs()) != 1 or len(shape) != 4:
            raise ValueError(
                f"{Path(self.path).name} does not take a single image of shape "
                f"(1, bands, rows, columns), but {shape}"
            )
        return session

    @property
    def image_size(self) -> int:
        """Side of the images of the model, in pixels."""
        *_, rows, cols = self.session.get_inputs()[0].shape
        if not isinstance(rows, int) or not isinstance(cols, int):
            if self.size is None:
                raise ValueError("the model accepts several sizes: set size")
            return int(self.size)
        if rows != cols:
            raise ValueError(f"the images of the model are not square: {rows} x {cols}")
        if self.size not in (None, rows):
            raise ValueError(f"the images of the model have {rows} pixels")
        return rows

    def scores(self, image: Raster) -> np.ndarray:
        """First output of the model for an image, without its first dimension."""
        put = self.session.get_inputs()[0]
        if isinstance(put.shape[1], int) and put.shape[1] != len(image.bands):
            raise ValueError(
                f"the model needs {put.shape[1]} bands, the image has {image.bands}"
            )
        kind = put.type.removeprefix("tensor(").removesuffix(")")
        dtype = {"float": "float32", "float16": "float16"}.get(kind, kind)
        mean, std = (
            np.asarray(value, dtype="float32").reshape(-1, 1, 1)
            for value in (self.mean, self.std)
        )
        pixels = image.data
        if (mean != 0).any() or (std != 1).any():
            if np.dtype(dtype).kind != "f":
                raise ValueError(f"mean and std cannot be used: the model gets {dtype}")
            pixels = (pixels.astype("float32") - mean) / std
        return self.session.run(None, {put.name: pixels[None].astype(dtype)})[0][0]

    # --- a window, for the series -----------------------------------------

    def _codes(self, image: Raster, border: int) -> tuple[tuple, np.ndarray, Any]:
        """Position of the core of a window, class of its pixels, and if they have
        data."""
        scores = self.scores(image)
        if scores.shape != (len(self.classes), *image.shape):
            raise ValueError(
                f"the model gives {scores.shape}, not a score for each of the "
                f"{len(self.classes)} classes and each pixel of {image.shape}"
            )
        used = [i for i, name in enumerate(self.classes) if name is not None]
        core = slice(border, image.shape[0] - border)
        best = scores[used][:, core, core].argmax(axis=0)
        codes = np.array(used, dtype="uint8")[best]
        x, y = image.origin
        shift = border * image.resolution
        return (x + shift, y - shift), codes, image.valid[core, core]

    def _boxes(self, image: Raster, border: int, score: float) -> np.ndarray:
        """Objects whose center is in the core of a window: xmin, ymin, xmax, ymax,
        score and class."""
        found = self.scores(image)
        count = len(self.classes)
        if found.ndim == 2 and found.shape[1] == count + 5:
            # YOLO 5 and 7: center, size, score of the object, scores of the classes
            sure = found[:, 5:] * found[:, 4:5]
        elif found.ndim == 2 and found.shape[0] == count + 4:
            # YOLO 8 and later: center, size, scores of the classes
            found = found.T
            sure = found[:, 4:]
        else:
            raise ValueError(
                f"the model gives {found.shape}, not the boxes of a YOLO model with "
                f"{count} classes"
            )
        sure = np.where([name is not None for name in self.classes], sure, 0)
        code = sure.argmax(axis=1)
        sure = sure[np.arange(len(sure)), code]
        col, row, width, height = found[:, :4].T
        low, high = border - _SHIFT, image.shape[0] - border + _SHIFT
        kept = (sure >= score) & (np.minimum(col, row) >= low)
        kept &= np.maximum(col, row) <= high
        x, y = image.origin
        sides = np.stack(
            [col - width / 2, -row - height / 2, col + width / 2, height / 2 - row]
        )
        boxes = sides[:, kept].astype("float64") * image.resolution
        boxes += np.array([x, y, x, y])[:, None]
        return unique(np.column_stack([boxes.T, sure[kept], code[kept]]))


def unique(boxes: np.ndarray) -> np.ndarray:
    """Leave out the boxes which cover the same object as a box with a better score."""
    boxes = boxes[np.argsort(-boxes[:, 4], kind="stable")]
    left, bottom, right, top = boxes[:, :4].T
    shapes = shapely.box(left, bottom, right, top)
    i, j = shapely.STRtree(shapes).query(shapes, "intersects")
    i, j = i[i < j], j[i < j]
    width = np.minimum(right[i], right[j]) - np.maximum(left[i], left[j])
    height = np.minimum(top[i], top[j]) - np.maximum(bottom[i], bottom[j])
    area = (right - left) * (top - bottom)
    same = width * height > _SAME * np.minimum(area[i], area[j])
    i, j = i[same], j[same]
    order = np.lexsort((j, i))
    kept = np.ones(len(boxes), dtype=bool)
    # one after the other: a box left out does not remove the others
    for better, worse in zip(i[order].tolist(), j[order].tolist(), strict=True):
        if kept[better]:
            kept[worse] = False
    return boxes[kept]
