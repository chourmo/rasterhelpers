from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely

from . import _plan, _reader
from ._pixels import inside
from ._stats import Parts
from .grid import Grid
from .raster import Raster

if TYPE_CHECKING:
    from .series import RasterSeries


@dataclass(frozen=True, eq=False, repr=False)
class Group:
    """Neighbor polygons, whose images are read together.

    Made by ``RasterSeries.groups``. A group does not need the others: groups can
    be used one after the other, or in several threads or processes.

    ``len(group)`` is the number of images. A loop on the group reads its files,
    each block once, then gives for each image the label of the polygon in the
    index, the number of the piece (0 when the polygon is not cut) and the
    ``Raster``.

    Attributes
    ----------
    labels : list
        Label of the polygon of each image, in the index of the polygons.
    pieces : list of int
        Number of the piece of each image.

    Examples
    --------
    >>> for group in series.groups(polygons):  # doctest: +SKIP
    ...     for label, piece, image in group:
    ...         print(label, image["red"].mean())
    """

    series: "RasterSeries"
    labels: list[Hashable]
    pieces: list[int]
    # row of each image in the table of polygons
    _positions: np.ndarray
    _polygons: np.ndarray
    _windows: np.ndarray
    _bands: tuple[list[str], list[int]]
    _factor: int

    def __len__(self) -> int:
        return len(self.labels)

    def __repr__(self) -> str:
        bounds = tuple(round(value, 2) for value in self.bounds)
        return f"Group({len(self)} images, bounds={bounds})"

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(xmin, ymin, xmax, ymax)`` of the images."""
        row, col, height, width = self._windows.T
        (x, y), resolution = self.series.grid.origin, self.series.grid.resolution
        return (
            float(x + col.min() * resolution),
            float(y - (row + height).max() * resolution),
            float(x + (col + width).max() * resolution),
            float(y - row.min() * resolution),
        )

    def __iter__(self) -> Iterator[tuple[Hashable, int, Raster]]:
        tiles, files = self.series._window_tiles(self._windows)
        blocks = _plan.window_blocks(
            self._windows, self.series.grid.tile_size, tiles, files
        )
        _, once, number = np.unique(blocks.key, return_index=True, return_inverse=True)
        factor = _reader.decoded_factor(files, self._factor)
        read = list(self.series._read_blocks(blocks.take(once), files, factor))
        held = {i: (data, valid) for i, data, valid in read}
        del read
        # the blocks of an image follow each other
        order = np.argsort(blocks.item, kind="stable")
        ends = np.cumsum(np.bincount(blocks.item, minlength=len(self)))
        # a block is released after the last image which needs it
        last = np.zeros(len(once), dtype="int64")
        np.maximum.at(last, number, blocks.item)
        for i, end in enumerate(ends.tolist()):
            part = order[ends[i - 1] if i else 0 : end]
            found = [(j, *held[n]) for j, n in _present(part, number, held)]
            image = self.series._image(
                self._windows[i],
                blocks,
                files,
                found,
                self._polygons[i],
                self._bands,
                self._factor,
            )
            for n in number[part[last[number[part]] == i]].tolist():
                held.pop(n, None)
            del found
            yield self.labels[i], self.pieces[i], image


def _present(part, number, held) -> list[tuple[int, int]]:
    """Blocks of an image which have data."""
    pairs = zip(part.tolist(), number[part].tolist(), strict=True)
    return [(j, n) for j, n in pairs if n in held]


def map_group(task: tuple[Group, Callable[[Raster], Any]]) -> list[tuple]:
    """Result of a function for each image: position, piece, if the function was
    called and its result."""
    group, function = task
    results = []
    for i, (label, piece, image) in enumerate(group):
        result, called = None, bool(image.valid.any())
        if called:
            try:
                result = function(image)
            except Exception as error:
                error.add_note(f"for the polygon {label!r}, piece {piece}")
                raise
        results.append((int(group._positions[i]), piece, called, result))
    return results


def make_images(
    series: "RasterSeries",
    polygons: np.ndarray,
    margin: float,
    factor: int,
    max_pixels: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Images of polygons: position of the polygon, piece, polygon and window.

    The polygons larger than ``max_pixels`` are cut in pieces; those without any
    tile have no piece.
    """
    grid = series.grid
    known = np.flatnonzero(polygons != None)  # noqa: E711
    windows = polygon_windows(grid, polygons[known], 0, factor)
    large = windows[:, 2] * windows[:, 3] > max_pixels
    positions, pieces = [known[~large]], [np.zeros((~large).sum(), dtype="int64")]
    shapes = [polygons[known[~large]]]
    side = int(max_pixels**0.5) // factor * factor
    limits = grid._window(series.bounds)
    # a turn by large polygon: each has its own squares
    for i in np.flatnonzero(large).tolist():
        parts = _plan.split(
            polygons[known[i]], tuple(windows[i].tolist()), limits, grid, side
        )
        positions.append(np.full(len(parts), known[i]))
        pieces.append(np.arange(len(parts)))
        shapes.append(parts)
    shapes = np.concatenate(shapes)
    windows = polygon_windows(grid, shapes, margin, factor)
    return np.concatenate(positions), np.concatenate(pieces), shapes, windows


def polygon_windows(
    grid: Grid, polygons: np.ndarray, margin: float = 0, factor: int = 1
) -> np.ndarray:
    """First row, first column, height and width of the pixels of polygons."""
    return np.array(
        [grid._window(b, margin, factor) for b in shapely.bounds(polygons).tolist()],
        dtype="int64",
    ).reshape(-1, 4)


def zonal_group(task: tuple) -> tuple[np.ndarray, list[list]]:
    """Statistics of polygons, block by block: positions and rows of values."""
    series, positions, polygons, functions, selected = task
    windows = polygon_windows(series.grid, polygons)
    tiles, files = series._window_tiles(windows)
    blocks, full = _plan.polygon_blocks(polygons, series.grid, tiles, files)
    parts = [[Parts(functions) for _ in selected] for _ in polygons]
    keys, once, number = np.unique(blocks.key, return_index=True, return_inverse=True)
    order = np.argsort(number, kind="stable")
    ends = np.cumsum(np.bincount(number, minlength=len(keys)))
    needed = blocks.take(once)
    for i, data, valid in series._read_blocks(needed, files):
        part = order[ends[i - 1] if i else 0 : ends[i]].tolist()
        row, col, height, width = series._block_window(needed, i, files)
        x = series.grid.origin[0] + col * series.grid.resolution
        y = series.grid.origin[1] - row * series.grid.resolution
        data, valid = data[selected][:, :height, :width], valid[:height, :width]
        for j in part:
            item = int(blocks.item[j])
            mask = valid
            if not full[j]:
                mask = valid & inside(
                    polygons[item], (x, y), series.grid.resolution, (height, width)
                )
            for band, found in zip(data, parts[item], strict=True):
                found.add(band[mask])
    rows = [[value for band in bands for value in band.results()] for bands in parts]
    return positions, rows
