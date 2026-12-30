"""Where to put the windows of a fixed size which cover an area."""

import numpy as np
import shapely

from ._pixels import inside, ranges

# a window is this number of cells wide, or a bit more: finer cells give a few less
# windows, and take longer
_CELLS = 16


def cell_size(step: int) -> int:
    """Pixels of the side of a cell: the cells of a window lose as few of its pixels
    as possible."""
    largest = max(step // _CELLS, 1)
    sizes = np.arange(max(largest // 2, 1), largest + 1)
    return int(sizes[::-1][np.argmin(step % sizes[::-1])])


def touched_cells(
    polygon: shapely.Geometry,
    origin: tuple[float, float],
    side: float,
    shape: tuple[int, int],
) -> np.ndarray:
    """If a polygon touches each cell of a grid: ``origin`` is its top left corner and
    ``side`` the size of a cell."""
    touched = inside(polygon, origin, side, shape)
    rings = shapely.get_rings(shapely.get_parts(polygon))
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    # in cells, columns then rows
    place = (xy - origin) / (side, -side)
    kept = np.flatnonzero(ring[1:] == ring[:-1])
    start, end = place[kept], place[kept + 1]
    # the edges are cut where they enter another cell
    edge, along = [np.tile(np.arange(len(kept)), 2)], [np.repeat([0.0, 1.0], len(kept))]
    for axis in (0, 1):
        low = np.minimum(start[:, axis], end[:, axis])
        high = np.maximum(start[:, axis], end[:, axis])
        owner, line = ranges(
            np.floor(low).astype("int64") + 1, np.ceil(high).astype("int64")
        )
        length = end[owner, axis] - start[owner, axis]
        edge.append(owner)
        along.append((line - start[owner, axis]) / length)
    edge, along = np.concatenate(edge), np.concatenate(along)
    order = np.lexsort((along, edge))
    edge, along = edge[order], along[order]
    same = np.flatnonzero(edge[1:] == edge[:-1])
    middle = (along[same] + along[same + 1])[:, None] / 2
    edge = edge[same]
    col, row = np.floor(start[edge] + middle * (end[edge] - start[edge])).T
    row = np.clip(row, 0, shape[0] - 1).astype("int64")
    col = np.clip(col, 0, shape[1] - 1).astype("int64")
    touched[row, col] = True
    return touched


def _cover(cells: np.ndarray, size: int, shift: int) -> tuple[np.ndarray, np.ndarray]:
    """First row and column of the squares of ``size`` cells which cover cells, in
    bands of ``size`` rows: in each one, a square starts at the first cell which is not
    covered yet."""
    starts = np.arange(-shift, cells.shape[0], size)
    used = np.logical_or.reduceat(cells, np.maximum(starts, 0), axis=0)
    band, col = np.nonzero(used)
    if not len(band):
        return band, col
    # the cells of all the bands on a line, far from those of the next band
    width = cells.shape[1] + size
    place = band * width + col
    first = np.flatnonzero(np.diff(band, prepend=-1))
    last = np.append(first[1:], len(band))
    found = []
    # a square by band at each turn
    while len(first):
        found.append(place[first])
        first = np.searchsorted(place, place[first] + size)
        kept = first < last
        first, last = first[kept], last[kept]
    band, col = np.divmod(np.sort(np.concatenate(found)), width)
    return starts[band], col


def bands(cells: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """First row and column of squares of ``size`` cells which cover all the cells
    which are True, without overlaps.

    The squares are in bands, along the rows or the columns: the first bands which
    need the fewest squares, among all their positions. To cover cells with the
    fewest squares is a hard problem (the shifting strategy of Hochbaum and Maass, 1985,
    is close to this one).
    """
    best = None
    for turned, some in enumerate((cells, cells.T)):
        for shift in range(size):
            found = _cover(some, size, shift)
            if best is None or len(found[0]) < len(best[0]):
                best = found[::-1] if turned else found
    row, col = best
    order = np.lexsort((col, row))
    return row[order], col[order]
