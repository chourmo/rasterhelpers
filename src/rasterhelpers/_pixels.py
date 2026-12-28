"""Computations on arrays of pixels."""

import numpy as np
import pyproj
import shapely

# side, in pixels, of the squares tested at once against a polygon
_CELL = 64
# number of pixels computed at once
_CHUNK = 16_000_000


def inside(
    polygon: shapely.Geometry,
    origin: tuple[float, float],
    resolution: float,
    shape: tuple[int, int],
) -> np.ndarray:
    """If the center of each pixel is in a polygon.

    Squares of pixels are tested first: only those crossed by the outline of the
    polygon are tested pixel by pixel.
    """
    height, width = shape
    shapely.prepare(polygon)
    rows, cols = np.arange(0, height, _CELL), np.arange(0, width, _CELL)
    row, col = (a.ravel() for a in np.meshgrid(rows, cols, indexing="ij"))
    boxes = shapely.box(
        origin[0] + col * resolution,
        origin[1] - np.minimum(row + _CELL, height) * resolution,
        origin[0] + np.minimum(col + _CELL, width) * resolution,
        origin[1] - row * resolution,
    )
    full = shapely.contains_properly(polygon, boxes)
    crossed = shapely.intersects(polygon, boxes) & ~full

    grid_shape = (len(rows), len(cols))
    mask = full.reshape(grid_shape).repeat(_CELL, axis=0).repeat(_CELL, axis=1)
    mask = mask[:height, :width]

    step = np.arange(_CELL)
    row = (row[crossed][:, None, None] + step[None, :, None]).repeat(_CELL, axis=2)
    col = (col[crossed][:, None, None] + step[None, None, :]).repeat(_CELL, axis=1)
    kept = (row < height) & (col < width)
    row, col = row[kept], col[kept]
    mask[row, col] = shapely.contains_xy(
        polygon,
        origin[0] + (col + 0.5) * resolution,
        origin[1] - (row + 0.5) * resolution,
    )
    return mask


def reduce(
    data: np.ndarray,
    valid: np.ndarray,
    factor: int,
    fill: float,
    how: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Mean, sum, min or max of the valid pixels of squares of ``factor`` pixels.

    The result is valid where at least one pixel is; the means of integers are
    rounded to the nearest, a half to the nearest even number. The sums are int64
    or float64, the others have the type of the pixels.
    """
    bands, height, width = data.shape
    height, width = height // factor, width // factor
    integer = data.dtype.kind in "iub"
    # int64 sums are exact for the integers of 32 bits or less
    total = "int64" if integer and data.dtype.itemsize <= 4 else "float64"
    dtype = np.dtype(total) if how == "sum" else data.dtype
    if how in ("min", "max") and data.dtype.kind == "b":
        raise ValueError("no min or max of booleans, use astype")
    out = np.empty((bands, height, width), dtype=dtype)
    out_valid = np.empty((height, width), dtype=bool)
    # value of the pixels without data, which does not change the result
    neutral = 0
    if how in ("min", "max"):
        limits = np.iinfo(data.dtype) if integer else np.finfo(data.dtype)
        neutral = limits.max if how == "min" else limits.min
    rows = max(_CHUNK // max(width * factor * factor * bands, 1), 1)
    for start in range(0, height, rows):
        part = slice(start, min(start + rows, height))
        source = slice(part.start * factor, part.stop * factor)
        shape = (part.stop - part.start, factor, width, factor)
        pixels = data[:, source, : width * factor].reshape(bands, *shape)
        known = valid[source, : width * factor].reshape(shape)
        if known.all():
            count = np.full((shape[0], width), factor * factor)
        else:
            count = known.sum(axis=(1, 3))
            pixels = np.where(known, pixels, np.array(neutral, data.dtype))
        # along the columns first: the memory is read in order
        if how in ("min", "max"):
            function = np.min if how == "min" else np.max
            result = function(function(pixels, axis=4), axis=2)
        else:
            result = pixels.sum(axis=4, dtype=total).sum(axis=2)
            if how == "mean":
                result = result / np.maximum(count, 1)
                if integer:
                    result = np.rint(result)
        out_valid[part] = count > 0
        out[:, part] = np.where(count > 0, result, fill)
    return out, out_valid


def resample(
    data: np.ndarray,
    valid: np.ndarray,
    source: tuple[pyproj.CRS, tuple[float, float], float],
    target: tuple[pyproj.CRS, tuple[float, float], float],
    shape: tuple[int, int],
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Values of an image at the centers of the pixels of another one.

    ``source`` and ``target`` are the CRS, the origin and the resolution of the
    two images. A pixel is valid when the nearest pixel of the source is.
    """
    crs, origin, resolution = source
    to_crs, to_origin, to_resolution = target
    height, width = shape
    out = np.zeros((data.shape[0], height, width), dtype=data.dtype)
    out_valid = np.zeros((height, width), dtype=bool)
    transformer = None
    if crs != to_crs:
        transformer = pyproj.Transformer.from_crs(to_crs, crs, always_xy=True)
    rows = max(_CHUNK // 8 // max(width, 1), 1)
    for start in range(0, height, rows):
        stop = min(start + rows, height)
        x = to_origin[0] + (np.arange(width) + 0.5) * to_resolution
        y = to_origin[1] - (np.arange(start, stop) + 0.5) * to_resolution
        x, y = (a.ravel() for a in np.meshgrid(x, y))
        if transformer is not None:
            x, y = transformer.transform(x, y)
        # in pixels of the source; infinite when the point has no coordinates
        col, row = (x - origin[0]) / resolution, (origin[1] - y) / resolution
        inside = (col >= 0) & (row >= 0)
        inside &= (col < data.shape[2]) & (row < data.shape[1])
        position = np.flatnonzero(inside)
        col, row = col[position], row[position]
        nearest = row.astype("int64"), col.astype("int64")
        known = valid[nearest]
        position = position[known]
        if method == "nearest":
            values = data[:, nearest[0][known], nearest[1][known]]
        else:
            values = _bilinear(data, valid, row[known] - 0.5, col[known] - 0.5)
        out[:, start:stop].reshape(len(out), -1)[:, position] = values
        out_valid[start:stop].reshape(-1)[position] = True
    return out, out_valid


def _bilinear(data, valid, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    """Weighted mean of the 4 nearest pixels, without those which have no data.

    ``row`` and ``col`` are integers at the centers of the pixels.
    """
    top, left = np.floor(row), np.floor(col)
    down, right = row - top, col - left
    total = np.zeros((data.shape[0], len(row)))
    weights = np.zeros(len(row))
    for step_row, step_col in ((0, 0), (0, 1), (1, 0), (1, 1)):
        # the last pixel is repeated on the edges
        r = np.clip(top + step_row, 0, data.shape[1] - 1).astype("int64")
        c = np.clip(left + step_col, 0, data.shape[2] - 1).astype("int64")
        weight = (down if step_row else 1 - down) * (right if step_col else 1 - right)
        weight = weight * valid[r, c]
        total += np.where(weight > 0, data[:, r, c], 0) * weight
        weights += weight
    # the nearest pixel is valid, its weight is at least 1/4
    mean = total / weights
    return np.rint(mean) if data.dtype.kind in "iu" else mean
