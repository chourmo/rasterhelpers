"""Obstacles around points on a surface model. No file is read here."""

from dataclasses import dataclass, field

import numpy as np

# first step along a ray, in pixels: the pixel of the point and its neighbors are
# mostly noise of the surface
FIRST = 1.5
# length of a step, as a part of the distance to the point
GROWTH = 0.05
# the surface is over the point, such as a tree or a bridge, above this height
COVER = 2.0
# number of points computed together, for the memory
CHUNK = 20_000


def steps(far: float) -> tuple[np.ndarray, np.ndarray]:
    """Distances along a ray and length of the steps, in pixels: each pixel near the
    point, then longer and longer steps."""
    near = np.arange(FIRST, min(far, 1 / GROWTH), 1.0)
    count = np.log(max(far / (1 / GROWTH), 1)) / np.log1p(GROWTH)
    distant = 1 / GROWTH * (1 + GROWTH) ** np.arange(np.ceil(count))
    distances = np.concatenate([near, distant])
    return distances, np.maximum(distances * GROWTH, 1.0)


@dataclass(frozen=True, eq=False)
class Surface:
    """Altitudes in squares of 1, 2, 4... pixels: the highest of each square, so that
    long steps miss few tops. ``-inf`` without data."""

    altitudes: np.ndarray
    levels: list[np.ndarray] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "levels", [self.altitudes])

    def level(self, number: int) -> np.ndarray:
        while len(self.levels) <= number:
            last = self.levels[-1]
            height, width = last.shape
            pad = ((0, height % 2), (0, width % 2))
            last = np.pad(last, pad, constant_values=-np.inf)
            squares = last.reshape(last.shape[0] // 2, 2, last.shape[1] // 2, 2)
            self.levels.append(squares.max(axis=(1, 3)))
        return self.levels[number]

    def tangents(
        self,
        row: np.ndarray,
        col: np.ndarray,
        altitude: np.ndarray,
        azimuth: float,
        far: float,
        pixel: float,
    ) -> np.ndarray:
        """Highest obstacle of each point in a direction: tangent of its angle above
        the horizontal, ``-inf`` when nothing is known.

        ``row`` and ``col`` are positions in pixels, with decimals; ``azimuth`` is in
        radians from the top of the image, clockwise; ``far`` is in pixels and
        ``pixel`` is the size of a pixel, in the unit of the altitudes.
        """
        distances, sizes = steps(far)
        levels = _levels(sizes)
        best = np.full(len(row), -np.inf, dtype="float32")
        rows = row[:, None] - distances.astype("float32") * np.cos(azimuth)
        cols = col[:, None] + distances.astype("float32") * np.sin(azimuth)
        for number in np.unique(levels).tolist():
            part = levels == number
            image = self.level(number)
            # a floor: -0.5 is out of the image
            r = np.floor(rows[:, part] / 2**number).astype("int32")
            c = np.floor(cols[:, part] / 2**number).astype("int32")
            out = (r < 0) | (c < 0) | (r >= image.shape[0]) | (c >= image.shape[1])
            r[out], c[out] = 0, 0
            rise = image[r, c] - altitude[:, None]
            rise[out] = -np.inf
            rise /= (distances[part] * pixel).astype("float32")
            np.maximum(best, rise.max(axis=1), out=best)
        return best


def _levels(sizes: np.ndarray) -> np.ndarray:
    # squares of half a step or less: squares of a step would not miss anything, but
    # they widen the obstacles, and the result is worse on real surfaces
    return np.floor(np.log2(np.maximum(sizes / 2, 1))).astype("int64")
