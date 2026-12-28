from dataclasses import dataclass

import numpy as np
import pyproj
import shapely

from .grid import Bounds, crs_name

# side, in pixels, of the squares tested at once against a polygon
_CELL = 64
# number of pixels averaged at once
_CHUNK = 16_000_000


@dataclass(frozen=True, eq=False, repr=False)
class Raster:
    """An image in memory, with its position.

    ``raster["red"]`` is the array of a band (rows, columns), and
    ``np.asarray(raster)`` the array of all the bands, so that a raster can be
    given to numpy functions. Two rasters are equal when their pixels and their
    position are.

    Attributes
    ----------
    data : numpy.ndarray
        Values of the pixels: bands, rows (from the north) and columns.
    valid : numpy.ndarray of bool
        Rows and columns: False where there is no tile, no data in the file, or
        outside of the polygon which was read.
    crs : pyproj.CRS
        Coordinate reference system.
    origin : tuple of float
        ``(x, y)`` of the top left corner of the image.
    resolution : float
        Size of a pixel, in the unit of the CRS.
    bands : list of str
        Names of the bands.
    """

    data: np.ndarray
    valid: np.ndarray
    crs: pyproj.CRS
    origin: tuple[float, float]
    resolution: float
    bands: list[str]

    def __post_init__(self) -> None:
        if self.data.ndim != 3 or self.data.shape[0] != len(self.bands):
            raise ValueError(
                f"data of shape {self.data.shape} for {len(self.bands)} bands"
            )
        if self.valid.shape != self.shape:
            raise ValueError(
                f"valid has the shape {self.valid.shape}, the image {self.shape}"
            )

    def __repr__(self) -> str:
        height, width = self.shape
        share = self.valid.mean() if self.valid.size else 0
        return (
            f"Raster({width} x {height} pixels, bands={self.bands}, "
            f"dtype={self.data.dtype.name!r}, crs={crs_name(self.crs)!r}, "
            f"origin={self.origin}, resolution={self.resolution}, "
            f"valid={share:.1%})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Raster):
            return NotImplemented
        return (
            self.bands == other.bands
            and self.origin == other.origin
            and self.resolution == other.resolution
            and self.crs == other.crs
            and self.data.dtype == other.data.dtype
            and np.array_equal(self.valid, other.valid)
            and np.array_equal(
                self.data, other.data, equal_nan=self.data.dtype.kind == "f"
            )
        )

    # the arrays can change
    __hash__ = None

    def __getitem__(self, band: str) -> np.ndarray:
        if band not in self.bands:
            raise KeyError(f"no band {band!r}, the bands are {self.bands}")
        return self.data[self.bands.index(band)]

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return np.array(self.data, dtype=dtype, copy=copy)

    @property
    def shape(self) -> tuple[int, int]:
        """Number of rows and of columns."""
        return self.data.shape[1:]

    @property
    def bounds(self) -> Bounds:
        """``(xmin, ymin, xmax, ymax)`` of the image."""
        height, width = self.shape
        x, y = self.origin
        return (x, y - height * self.resolution, x + width * self.resolution, y)

    @property
    def transform(self) -> tuple[float, float, float, float, float, float]:
        """From columns and rows to coordinates, in the order of the affine
        package: ``Affine(*raster.transform)`` for rasterio."""
        x, y = self.origin
        return (self.resolution, 0.0, x, 0.0, -self.resolution, y)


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
    data: np.ndarray, valid: np.ndarray, factor: int, fill: float
) -> tuple[np.ndarray, np.ndarray]:
    """Average of the valid pixels of squares of ``factor`` pixels.

    The result is valid where at least one pixel is; integers are rounded to the
    nearest, a half to the nearest even number.
    """
    bands, height, width = data.shape
    height, width = height // factor, width // factor
    out = np.empty((bands, height, width), dtype=data.dtype)
    out_valid = np.empty((height, width), dtype=bool)
    integer = data.dtype.kind in "iu"
    # int64 sums are exact for the integers of 32 bits or less
    total = "int64" if integer and data.dtype.itemsize <= 4 else "float64"
    rows = max(_CHUNK // max(width * factor * factor * bands, 1), 1)
    for start in range(0, height, rows):
        part = slice(start, min(start + rows, height))
        source = slice(part.start * factor, part.stop * factor)
        shape = (part.stop - part.start, factor, width, factor)
        pixels = data[:, source].reshape(bands, *shape)
        known = valid[source].reshape(shape)
        if known.all():
            count = np.full((shape[0], width), factor * factor)
        else:
            count = known.sum(axis=(1, 3))
            pixels = np.where(known, pixels, np.zeros((), data.dtype))
        # along the columns first: the memory is read in order
        sums = pixels.sum(axis=4, dtype=total).sum(axis=2)
        mean = sums / np.maximum(count, 1)
        if integer:
            mean = np.rint(mean)
        out_valid[part] = count > 0
        out[:, part] = np.where(count > 0, mean, fill)
    return out, out_valid
