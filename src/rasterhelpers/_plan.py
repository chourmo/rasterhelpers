"""Which blocks of the files are needed, and how to share the work."""

from collections.abc import Callable, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import shapely

from ._pixels import ranges
from ._reader import TiffFile
from .grid import Grid


@dataclass(frozen=True, eq=False)
class Blocks:
    """Blocks needed by items (images or polygons): a value by item and block."""

    item: np.ndarray
    # position of the tile in the series
    tile: np.ndarray
    block_x: np.ndarray
    block_y: np.ndarray
    # size of the decoded block
    size: np.ndarray

    def __len__(self) -> int:
        return len(self.item)

    def take(self, positions: np.ndarray) -> "Blocks":
        return Blocks(
            self.item[positions],
            self.tile[positions],
            self.block_x[positions],
            self.block_y[positions],
            self.size[positions],
        )

    @property
    def key(self) -> np.ndarray:
        """A number by block, the same for all the items, sorted as in the files."""
        return (self.tile << 42) + (self.block_y << 21) + self.block_x


def window_tiles(windows: np.ndarray, size: int) -> tuple[np.ndarray, ...]:
    """Tiles which cover windows (first row, first column, height, width).

    Position of the window, ``tile_x`` and ``tile_y``.
    """
    row, col, height, width = windows.T
    item, tile_y = ranges(row // size, (row + height - 1) // size + 1)
    owner, tile_x = ranges((col // size)[item], ((col + width - 1) // size + 1)[item])
    return item[owner], tile_x, tile_y[owner]


def window_blocks(
    windows: np.ndarray,
    size: int,
    tiles: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    files: dict[int, TiffFile],
) -> Blocks:
    """Blocks which cover windows.

    ``tiles`` are the item, the position in the series, ``tile_x`` and ``tile_y``
    of the tiles which exist.
    """
    item, tile, tile_x, tile_y = tiles
    row, col, height, width = windows[item].T
    used, code = np.unique(tile, return_inverse=True)
    used = [files[i] for i in used.tolist()]
    block_height = np.array([f.block_height for f in used], dtype="int64")[code]
    block_width = np.array([f.block_width for f in used], dtype="int64")[code]
    block_bytes = np.array([f.block_bytes for f in used], dtype="int64")[code]
    # of the window in the tile
    top, left = row - tile_y * size, col - tile_x * size
    owner, block_y = ranges(
        np.maximum(top, 0) // block_height,
        (np.minimum(top + height, size) - 1) // block_height + 1,
    )
    first = np.maximum(left, 0) // block_width
    last = (np.minimum(left + width, size) - 1) // block_width + 1
    again, block_x = ranges(first[owner], last[owner])
    owner = owner[again]
    return Blocks(item[owner], tile[owner], block_x, block_y[again], block_bytes[owner])


def polygon_blocks(
    polygons: np.ndarray,
    grid: Grid,
    tiles: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    files: dict[int, TiffFile],
) -> tuple[Blocks, np.ndarray]:
    """Blocks which touch polygons, and if they are inside of the polygon.

    ``tiles`` are those of the bounds of the polygons, as in window_blocks.
    """
    item, tile, tile_x, tile_y = tiles
    size, resolution = grid.tile_size, grid.resolution
    order = np.argsort(tile, kind="stable")
    parts, full = [], []
    # one spatial index by tile
    for some in np.split(order, np.flatnonzero(np.diff(tile[order])) + 1):
        if not len(some):
            continue
        file = files[int(tile[some[0]])]
        rows, columns = file.stored.shape
        block_y, block_x = (a.ravel() for a in np.indices((rows, columns)))
        x = grid.origin[0] + tile_x[some[0]] * size * resolution
        y = grid.origin[1] - tile_y[some[0]] * size * resolution
        # the last blocks go past the tile
        boxes = shapely.box(
            x + block_x * file.block_width * resolution,
            y - np.minimum((block_y + 1) * file.block_height, size) * resolution,
            x + np.minimum((block_x + 1) * file.block_width, size) * resolution,
            y - block_y * file.block_height * resolution,
        )
        shapes = polygons[item[some]]
        shape, block = shapely.STRtree(boxes).query(shapes, predicate="intersects")
        shapely.prepare(shapes)
        full.append(shapely.contains_properly(shapes[shape], boxes[block]))
        parts.append(
            Blocks(
                item[some][shape],
                tile[some][shape],
                block_x[block],
                block_y[block],
                np.full(len(block), file.block_bytes, dtype="int64"),
            )
        )
    if not parts:
        empty = np.array([], dtype="int64")
        return Blocks(empty, empty, empty, empty, empty), empty.astype(bool)
    names = ("item", "tile", "block_x", "block_y", "size")
    blocks = Blocks(*(np.concatenate([getattr(p, n) for p in parts]) for n in names))
    return blocks, np.concatenate(full)


def split(
    polygon: shapely.Geometry,
    window: tuple[int, int, int, int],
    limits: tuple[int, int, int, int],
    grid: Grid,
    side: int,
) -> np.ndarray:
    """Cut a polygon in squares of ``side`` pixels: parts of the polygon.

    The squares follow the edges of the pixels: the center of a pixel is in one
    part only. Those out of the tiles (``limits``) are left out.
    """
    row, col, height, width = window
    top, left = max(row, limits[0]), max(col, limits[1])
    bottom = min(row + height, limits[0] + limits[2])
    right = min(col + width, limits[1] + limits[3])
    if top >= bottom or left >= right:
        return np.array([], dtype=object)
    # from the corner of the window, which is a multiple of the factor
    rows = np.arange(row + (top - row) // side * side, bottom, side)
    cols = np.arange(col + (left - col) // side * side, right, side)
    top, left = (a.ravel() for a in np.meshgrid(rows, cols, indexing="ij"))

    x, y = grid.origin
    resolution = grid.resolution
    boxes = shapely.box(
        x + left * resolution,
        y - (top + side) * resolution,
        x + (left + side) * resolution,
        y - top * resolution,
    )
    if not shapely.is_valid(polygon):
        polygon = shapely.make_valid(polygon)
    shapely.prepare(polygon)
    boxes = boxes[shapely.intersects(polygon, boxes)]
    # a square which only touches the polygon gives lines or points
    parts, square = shapely.get_parts(
        shapely.intersection(polygon, boxes), return_index=True
    )
    nested, owner = shapely.get_parts(parts, return_index=True)
    kept = shapely.get_type_id(nested) == shapely.GeometryType.POLYGON
    return shapely.multipolygons(
        nested[kept], indices=np.unique(square[owner[kept]], return_inverse=True)[1]
    )


def bisect(centers: np.ndarray, blocks: Blocks, limit: int) -> list[np.ndarray]:
    """Share items in groups of neighbors, which need at most ``limit`` bytes.

    A group is cut in two halves along its longest side until its blocks, each
    counted once, are under the limit. The groups follow each other in space. A
    group has at least one item, even above the limit.
    """
    key = blocks.key
    left_side = np.zeros(len(centers), dtype=bool)
    groups = []
    todo = [(np.arange(len(centers)), np.arange(len(blocks)))]
    while todo:
        items, needed = todo.pop()
        if not len(items):
            continue
        _, once = np.unique(key[needed], return_index=True)
        if len(items) == 1 or blocks.size[needed[once]].sum() <= limit:
            groups.append(items)
            continue
        axis = np.ptp(centers[items], axis=0).argmax()
        order = items[np.argsort(centers[items, axis], kind="stable")]
        weight = np.bincount(blocks.item[needed], minlength=len(centers))[order]
        weight = weight.cumsum()
        middle = np.searchsorted(weight, weight[-1] / 2) + 1
        middle = min(max(int(middle), 1), len(order) - 1)
        left_side[order[:middle]] = True
        left_side[order[middle:]] = False
        is_left = left_side[blocks.item[needed]]
        # the last one is taken first
        todo.append((order[middle:], needed[~is_left]))
        todo.append((order[:middle], needed[is_left]))
    return groups


def run[T, R](
    function: Callable[[T], R],
    tasks: Sequence[T],
    workers: int,
    executor: Executor | None,
) -> list[R]:
    """Results of a function, in the order of the tasks.

    The first error stops the tasks which are not started.
    """
    if workers != int(workers) or workers < 1:
        raise ValueError(f"workers is a number of threads, not {workers}")
    if executor is None and (workers == 1 or len(tasks) < 2):
        return [function(task) for task in tasks]
    own = ThreadPoolExecutor(int(workers)) if executor is None else None
    futures = []
    try:
        futures = [(executor or own).submit(function, task) for task in tasks]
        return [future.result() for future in futures]
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    finally:
        if own is not None:
            own.shutdown()
