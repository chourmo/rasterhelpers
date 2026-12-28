import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyproj
import shapely

from . import _pixels
from ._writer import write_tiff
from .grid import Bounds, Grid, check_margin, crs_name, polygon_area

_STATS: dict[str, Callable[[np.ndarray], float]] = {
    "count": len,
    "sum": np.sum,
    "mean": np.mean,
    "std": np.std,
    "min": np.min,
    "median": np.median,
    "max": np.max,
}
_DEFAULT_STATS = ("count", "mean", "std", "min", "median", "max")


@dataclass(frozen=True, eq=False, repr=False)
class Raster(np.lib.mixins.NDArrayOperatorsMixin):
    """An image in memory, with its position.

    ``raster["red"]`` is the array of a band (rows, columns),
    ``raster[["red", "green"]]`` a raster of some bands, and
    ``np.asarray(raster)`` the array of all the bands, so that a raster can be
    given to numpy functions.

    The operators and the functions of numpy which work pixel by pixel give a
    raster: ``surface - ground``, ``raster > 3``, ``np.sqrt(raster)``. The rasters
    must have the same position; a pixel is valid when it is in all of them. As in
    numpy, ``==`` compares the pixels (see ``equals`` for the whole raster), and
    the types are kept: ``a - b`` wraps around below 0 for unsigned integers, use
    ``astype`` first.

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

    # --- numpy ----------------------------------------------------------

    def __getitem__(self, band: str | list[str]) -> "np.ndarray | Raster":
        names = [band] if isinstance(band, str) else list(band)
        unknown = [name for name in names if name not in self.bands]
        if unknown or not names:
            raise KeyError(f"no bands {unknown}, the bands are {self.bands}")
        positions = [self.bands.index(name) for name in names]
        if isinstance(band, str):
            return self.data[positions[0]]
        return replace(self, data=self.data[positions], bands=names)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return np.array(self.data, dtype=dtype, copy=copy)

    def __bool__(self) -> bool:
        raise ValueError(
            "a raster is not true or false: use equals to compare two rasters, "
            "or its data and valid arrays"
        )

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs.get("out") is not None:
            return NotImplemented
        rasters = [value for value in inputs if isinstance(value, Raster)]
        first = max(rasters, key=lambda raster: len(raster.bands))
        valid = np.ones(first.shape, dtype=bool)
        for raster in rasters:
            first._check_position(raster)
            if len(raster.bands) not in (1, len(first.bands)):
                raise ValueError(f"bands {raster.bands} and {first.bands}")
            valid &= raster.valid
        arrays = [v.data if isinstance(v, Raster) else v for v in inputs]
        # a division by 0 gives an infinite value, or NaN and then no data
        with np.errstate(all="ignore"):
            results = getattr(ufunc, method)(*arrays, **kwargs)
        if isinstance(results, tuple):
            return tuple(first.with_data(data, valid) for data in results)
        return first.with_data(results, valid)

    def _check_position(self, other: "Raster") -> None:
        tolerance = self.resolution * 1e-3
        if not (
            self.crs == other.crs
            and self.shape == other.shape
            and math.isclose(self.resolution, other.resolution, rel_tol=1e-9)
            and math.dist(self.origin, other.origin) < tolerance
        ):
            raise ValueError(
                "the rasters do not have the same position, use align first: "
                f"{self} and {other}"
            )

    def equals(self, other: "Raster") -> bool:
        """If two rasters have the same position, bands, type and pixels."""
        return (
            isinstance(other, Raster)
            and self.bands == other.bands
            and self.origin == other.origin
            and self.resolution == other.resolution
            and self.crs == other.crs
            and self.data.dtype == other.data.dtype
            and np.array_equal(self.valid, other.valid)
            and np.array_equal(
                self.data, other.data, equal_nan=self.data.dtype.kind == "f"
            )
        )

    def astype(self, dtype) -> Self:
        """The same raster with another type of pixels."""
        with np.errstate(invalid="ignore"):
            return self.with_data(self.data.astype(dtype))

    def with_data(
        self,
        data: np.ndarray,
        valid: np.ndarray | None = None,
        bands: list[str] | None = None,
    ) -> Self:
        """A raster at the same position with other pixels.

        For the results of functions of numpy, scipy or scikit-image.

        Parameters
        ----------
        data : numpy.ndarray
            Pixels: rows and columns, or bands, rows and columns.
        valid : numpy.ndarray of bool, optional
            If the pixels have data, the same as this raster by default. The
            pixels which are NaN in all the bands have no data.
        bands : list of str, optional
            Names of the bands. By default those of this raster when their number
            is the same, else ``band_1``, ``band_2``...

        Returns
        -------
        Raster
        """
        data = np.asarray(data)
        data = data[None] if data.ndim == 2 else data
        if bands is None:
            bands = self.bands
            if data.shape[0] != len(bands):
                bands = [f"band_{i + 1}" for i in range(data.shape[0])]
        valid = self.valid if valid is None else np.asarray(valid, dtype=bool)
        if data.dtype.kind == "f" and data.shape[1:] == valid.shape:
            valid = valid & ~np.isnan(data).all(axis=0)
        return replace(self, data=data, valid=valid, bands=list(bands))

    # --- position -------------------------------------------------------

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

    def crop(self, area, margin: float = 0) -> Self:
        """Part of the image which covers an area.

        Parameters
        ----------
        area : tuple, shapely polygon, GeoSeries or GeoDataFrame
            Bounds or polygons, as in ``RasterSeries.read``. With polygons,
            ``valid`` is False outside of them.
        margin : float, default 0
            Distance added around the bounds, in the unit of the CRS.

        Returns
        -------
        Raster
            The part of the area which is in the image.
        """
        polygon, bounds = polygon_area(area, self.crs)
        part = self._window(bounds, check_margin(margin))
        if part is None:
            raise ValueError(f"the area is outside of the image: {bounds}")
        cropped = self._slice(*part)
        if polygon is None:
            return cropped
        return replace(cropped, valid=cropped.valid & cropped._inside(polygon))

    def _window(self, bounds: Bounds, margin: float = 0) -> tuple[slice, slice] | None:
        """Rows and columns of the image which cover bounds."""
        grid = Grid(self.crs, self.origin, self.resolution, 1)
        row, col, height, width = grid._window(bounds, margin)
        rows = slice(max(row, 0), min(row + height, self.shape[0]))
        cols = slice(max(col, 0), min(col + width, self.shape[1]))
        if rows.start >= rows.stop or cols.start >= cols.stop:
            return None
        return rows, cols

    def _slice(self, rows: slice, cols: slice) -> Self:
        x, y = self.origin
        origin = (x + cols.start * self.resolution, y - rows.start * self.resolution)
        return replace(
            self,
            data=self.data[:, rows, cols],
            valid=self.valid[rows, cols],
            origin=origin,
        )

    def _inside(self, polygon: shapely.Geometry) -> np.ndarray:
        return _pixels.inside(polygon, self.origin, self.resolution, self.shape)

    # --- resolution and projection --------------------------------------

    def coarsen(self, factor: int, how: str = "mean") -> Self:
        """Larger pixels, each from a square of ``factor`` pixels.

        Parameters
        ----------
        factor : int
            Number of pixels of the side of the squares, from the top left. The
            rows and columns left at the end are dropped.
        how : {"mean", "sum", "min", "max"}, default "mean"
            From the valid pixels. ``"sum"`` for quantities, such as inhabitants.
            Codes, such as land cover, have no mean.

        Returns
        -------
        Raster
        """
        if how not in ("mean", "sum", "min", "max"):
            raise ValueError(f"how is mean, sum, min or max, not {how!r}")
        if factor != int(factor) or not 1 <= factor <= min(self.shape):
            raise ValueError(
                f"factor is from 1 to {min(self.shape)} pixels, not {factor}"
            )
        data, valid = _pixels.reduce(self.data, self.valid, int(factor), 0, how)
        return replace(
            self, data=data, valid=valid, resolution=self.resolution * int(factor)
        )

    def align(self, other: "Raster", method: str = "bilinear") -> Self:
        """Move the image on the pixels of another one.

        The projection, the resolution and the size of the result are those of
        ``other``, so that the two rasters can be used in the same computation.

        Parameters
        ----------
        other : Raster
            The raster which gives the position.
        method : {"bilinear", "nearest"}, default "bilinear"
            Mean of the 4 nearest pixels, or value of the nearest one, for codes
            such as land cover.

        Returns
        -------
        Raster

        Notes
        -----
        Only the nearest pixels are used: ``coarsen`` this raster first when the
        pixels of ``other`` are much larger.
        """
        if method not in ("bilinear", "nearest"):
            raise ValueError(f"method is bilinear or nearest, not {method!r}")
        if method == "bilinear" and self.data.dtype.kind == "b":
            raise ValueError("no mean of booleans, use the nearest method")
        data, valid = _pixels.resample(
            self.data,
            self.valid,
            (self.crs, self.origin, self.resolution),
            (other.crs, other.origin, other.resolution),
            other.shape,
            method,
        )
        return replace(other, data=data, valid=valid, bands=self.bands)

    # --- statistics -----------------------------------------------------

    def stats(self, functions: Sequence[str] = _DEFAULT_STATS) -> pd.DataFrame:
        """Statistics of the valid pixels, a row by band.

        Parameters
        ----------
        functions : sequence of str
            Among ``count``, ``sum``, ``mean``, ``std`` (of the population),
            ``min``, ``median`` and ``max``.

        Returns
        -------
        pandas.DataFrame
            Empty when there is no valid pixel, but for the count.
        """
        functions = _check_functions(functions)
        rows = [_compute(band[self.valid], functions) for band in self.data]
        return _table(rows, functions, pd.Index(self.bands, name="band"))

    def zonal(
        self,
        polygons: gpd.GeoSeries | gpd.GeoDataFrame,
        functions: Sequence[str] = _DEFAULT_STATS,
    ) -> pd.DataFrame:
        """Statistics of the valid pixels in each polygon.

        A pixel is in a polygon when its center is.

        Parameters
        ----------
        polygons : geopandas.GeoSeries or geopandas.GeoDataFrame
            Polygons, in any CRS. They may overlap.
        functions : sequence of str
            As in ``stats``.

        Returns
        -------
        pandas.DataFrame
            Columns such as ``red_mean``, with the index of the polygons; empty
            for the polygons without valid pixel, but for the count.
        """
        functions = _check_functions(functions)
        if not isinstance(polygons, gpd.GeoDataFrame | gpd.GeoSeries):
            raise TypeError("polygons must be a GeoSeries or a GeoDataFrame")
        shapes = polygons.geometry
        if shapes.crs is None:
            raise ValueError("the polygons have no CRS, set it with set_crs")
        shapes = shapes.to_crs(self.crs)
        # -1: missing geometry
        kinds = [shapely.GeometryType.POLYGON, shapely.GeometryType.MULTIPOLYGON, -1]
        if not np.isin(shapely.get_type_id(shapes.array), kinds).all():
            raise ValueError("all the geometries must be polygons")
        # each polygon has its own window of the image: one turn by polygon
        rows = []
        for shape in shapes:
            pixels = self.data[:, :0, 0]
            if shape is not None and not shape.is_empty:
                window = self._window(shape.bounds)
                if window is not None:
                    part = self._slice(*window)
                    pixels = part.data[:, part.valid & part._inside(shape)]
            rows.append([v for band in pixels for v in _compute(band, functions)])
        names = [f"{band}_{name}" for band in self.bands for name in functions]
        return _table(rows, names, polygons.index)

    # --- tables ---------------------------------------------------------

    def to_frame(self) -> pd.DataFrame:
        """The valid pixels, a row by pixel.

        Returns
        -------
        pandas.DataFrame
            ``x`` and ``y`` of the center of the pixels, and a column by band.
        """
        row, col = np.nonzero(self.valid)
        columns = {
            "x": self.origin[0] + (col + 0.5) * self.resolution,
            "y": self.origin[1] - (row + 0.5) * self.resolution,
        }
        columns |= {
            name: band[row, col]
            for name, band in zip(self.bands, self.data, strict=True)
        }
        return pd.DataFrame({name: _arrow(values) for name, values in columns.items()})

    def to_geodataframe(self, squares: bool = False) -> gpd.GeoDataFrame:
        """The valid pixels as points, or as squares.

        Parameters
        ----------
        squares : bool, default False
            Geometry of the pixels: their center, or their outline.

        Returns
        -------
        geopandas.GeoDataFrame
            A column by band. For small images: one geometry by pixel.
        """
        frame = self.to_frame()
        x, y = (frame.pop(name).to_numpy(dtype="float64") for name in ("x", "y"))
        half = self.resolution / 2
        geometry = (
            shapely.box(x - half, y - half, x + half, y + half)
            if squares
            else shapely.points(x, y)
        )
        return gpd.GeoDataFrame(frame, geometry=geometry, crs=self.crs)

    @classmethod
    def from_frame(
        cls,
        data: pd.DataFrame,
        crs,
        resolution: float,
        x: str = "x",
        y: str = "y",
        max_pixels: int | None = 100_000_000,
    ) -> Self:
        """Make a raster from a table of regular points, such as gridded data.

        Parameters
        ----------
        data : pandas.DataFrame
            A row by pixel: the coordinates of its center, and a column of numbers
            by band. The other pixels have no data.
        crs : pyproj.CRS or anything it accepts
            Coordinate reference system.
        resolution : float
            Distance between two points.
        x, y : str, default "x" and "y"
            Columns of the coordinates.
        max_pixels : int or None, default 100_000_000
            Largest number of pixels of the image, None for no limit.

        Returns
        -------
        Raster
        """
        bands = [name for name in data.columns if name not in (x, y)]
        if data.empty or not bands:
            raise ValueError("the table needs at least a row and a band")
        left, top = data[x].min(), data[y].max()
        if pd.isna(left) or pd.isna(top) or data[[x, y]].isna().any(axis=None):
            raise ValueError("some coordinates are empty")
        col = (data[x].to_numpy(dtype="float64") - left) / resolution
        row = (top - data[y].to_numpy(dtype="float64")) / resolution
        shift = max(np.abs(a - np.rint(a)).max() for a in (row, col))
        if shift > 0.01:
            raise ValueError(f"the points are not on a grid of {resolution}")
        row, col = np.rint(row).astype("int64"), np.rint(col).astype("int64")
        height, width = int(row.max()) + 1, int(col.max()) + 1
        if max_pixels is not None and height * width > max_pixels:
            raise ValueError(
                f"{width} x {height} pixels, more than max_pixels ({max_pixels})"
            )
        if pd.DataFrame({"row": row, "col": col}).duplicated().any():
            raise ValueError("several rows for the same pixel")

        empty = data[bands].isna().to_numpy(dtype=bool)
        known = ~empty.all(axis=1)
        # integers cannot be empty in one band only
        partly = empty[known].any(axis=0)
        values = [
            data[name].astype("float64[pyarrow]").to_numpy("float64", na_value=np.nan)
            if some
            else data[name].where(known, 0).to_numpy(dtype=_numpy_dtype(data[name]))
            for name, some in zip(bands, partly, strict=True)
        ]
        image = np.zeros((len(bands), height, width), np.result_type(*values))
        valid = np.zeros((height, width), dtype=bool)
        image[:, row, col] = np.stack(values)
        valid[row, col] = known
        origin = (float(left) - resolution / 2, float(top) + resolution / 2)
        return cls(
            image,
            valid,
            pyproj.CRS.from_user_input(crs),
            origin,
            float(resolution),
            [str(name) for name in bands],
        )

    # --- output ---------------------------------------------------------

    def to_tiff(self, path: str | Path, nodata: float | None = None) -> None:
        """Write a compressed GeoTIFF, which ``RasterSeries`` can read.

        Parameters
        ----------
        path : str or pathlib.Path
            The file, replaced if it exists.
        nodata : float, optional
            Value of the pixels without data. NaN by default for floats; needed for
            integers when some pixels have no data, with a value which no valid
            pixel has in all its bands.
        """
        data = self.data
        if data.dtype.kind == "b":
            data = data.astype("uint8")
        if nodata is None:
            if data.dtype.kind == "f":
                nodata = math.nan
            elif not self.valid.all():
                raise ValueError("some pixels have no data: give a nodata value")
        else:
            value = np.array(nodata).astype(data.dtype)
            if not (value == nodata or (math.isnan(nodata) and np.isnan(value))):
                raise ValueError(f"nodata={nodata} is not a {data.dtype.name}")
            if ((data == value).all(axis=0) & self.valid).any():
                raise ValueError(f"some valid pixels have the nodata value {nodata}")
            nodata = value.item()
        if nodata is not None and not self.valid.all():
            data = np.where(self.valid, data, np.array(nodata, data.dtype))
        write_tiff(
            Path(path),
            data,
            self.crs,
            self.origin,
            self.resolution,
            self.bands,
            nodata,
        )

    def plot(self, band: str | None = None, ax=None, **kwargs):
        """Draw the image with matplotlib, which must be installed.

        Parameters
        ----------
        band : str, optional
            Band to draw. By default three bands of uint8 are drawn as colors, and
            the first band otherwise.
        ax : matplotlib.axes.Axes, optional
            Where to draw, in new axes by default.
        **kwargs
            Given to ``imshow``.

        Returns
        -------
        matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        if band is None and len(self.bands) == 3 and self.data.dtype == "uint8":
            # transparent without data
            alpha = np.where(self.valid, 255, 0).astype("uint8")
            pixels = np.dstack([*self.data, alpha])
        else:
            pixels = np.ma.array(self[band or self.bands[0]], mask=~self.valid)
        xmin, ymin, xmax, ymax = self.bounds
        ax.imshow(pixels, **({"extent": (xmin, xmax, ymin, ymax)} | kwargs))
        return ax


def _check_functions(functions: Sequence[str]) -> list[str]:
    functions = [functions] if isinstance(functions, str) else list(functions)
    unknown = [name for name in functions if name not in _STATS]
    if unknown or not functions:
        raise ValueError(f"no functions {unknown}, among {list(_STATS)}")
    return functions


def _compute(values: np.ndarray, functions: list[str]) -> list[float | None]:
    """Statistics of the values of a band, None without values."""
    if values.dtype.kind == "f":
        values = values[~np.isnan(values)]
        # the sums of float32 are not precise enough
        values = values.astype("float64", copy=False)
    if not len(values):
        return [0 if name == "count" else None for name in functions]
    return [
        _STATS[name](values).item() if name != "count" else len(values)
        for name in functions
    ]


def _table(rows: list[list], names: list[str], index: pd.Index) -> pd.DataFrame:
    columns = zip(*rows, strict=True) if rows else [[] for _ in names]
    return pd.DataFrame(
        {
            name: pd.array(
                list(values),
                dtype="int64[pyarrow]"
                if name.endswith("count")
                else "float64[pyarrow]",
            )
            for name, values in zip(names, columns, strict=True)
        },
        index=index,
    )


def _arrow(values: np.ndarray) -> pd.api.extensions.ExtensionArray:
    """Arrow array, where NaN is empty."""
    mask = np.isnan(values) if values.dtype.kind == "f" else None
    return pd.array(
        pa.array(values, mask=mask),
        dtype=pd.ArrowDtype(pa.from_numpy_dtype(values.dtype)),
    )


def _numpy_dtype(series: pd.Series) -> np.dtype:
    dtype = series.dtype
    dtype = getattr(dtype, "numpy_dtype", dtype)
    if not isinstance(dtype, np.dtype) or dtype.kind not in "iufb":
        raise ValueError(f"the column {series.name!r} is not a column of numbers")
    return dtype
