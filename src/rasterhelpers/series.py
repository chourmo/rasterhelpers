import json
import logging
import math
import os
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from typing import Self

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyproj

from . import _reader
from .grid import Bounds, Grid, area_geometry, check_margin
from .raster import Raster, inside, reduce

logger = logging.getLogger(__name__)

# key of the schema metadata of the index file, and version of its content
METADATA_KEY = b"rasterhelpers"
INDEX_VERSION = 1

_COLUMNS = ["tile_x", "tile_y", "path", "geometry"]
# distance, in pixels, between a tile and the grid
_TOLERANCE = 0.01


@dataclass(frozen=True, eq=False, repr=False)
class RasterSeries:
    """Aligned GeoTIFF tiles, read as one raster.

    All the files have the same grid, bands and type of pixels. Only their
    headers are read here: the pixels are read by ``sample`` and ``read``.

    ``len(series)`` is the number of tiles, and two series are equal when they
    have the same grid, bands and files.

    Attributes
    ----------
    grid : Grid
        Grid of the tiles.
    tiles : geopandas.GeoDataFrame
        A row by file: ``tile_x``, ``tile_y``, ``path`` and ``geometry``. Do not
        change it, make another series from a part of it.
    bands : list of str
        Names of the bands.
    dtype : str
        Type of the pixels, such as ``"uint8"``.
    nodata : float or None
        Value of the pixels without data.

    See Also
    --------
    RasterSeries.from_folder : make a series from files.
    RasterSeries.from_parquet : read a series saved with ``to_parquet``.

    Examples
    --------
    >>> series = RasterSeries.from_folder(  # doctest: +SKIP
    ...     "ortho", bands=["red", "green", "blue"]
    ... )
    >>> series.sample(points)  # doctest: +SKIP
    >>> series.read(polygon, factor=4)  # doctest: +SKIP
    """

    grid: Grid
    tiles: gpd.GeoDataFrame
    bands: list[str]
    dtype: str
    nodata: float | None = None

    def __post_init__(self) -> None:
        missing = [name for name in _COLUMNS if name not in self.tiles]
        if missing:
            raise ValueError(f"no columns {missing} in the tiles")
        twice = self.tiles.duplicated(["tile_x", "tile_y"], keep=False)
        if twice.any():
            names = [Path(path).name for path in self.tiles.loc[twice, "path"][:4]]
            raise ValueError(f"several files for the same tile: {names}")
        bands = list(self.bands)
        if not bands or len(set(bands)) != len(bands):
            raise ValueError(f"the bands need different names, not {bands}")
        object.__setattr__(self, "bands", bands)
        object.__setattr__(self, "dtype", np.dtype(self.dtype).name)

    # --- description ----------------------------------------------------

    def __repr__(self) -> str:
        nodata = "" if self.nodata is None else f", nodata={self.nodata}"
        return (
            f"RasterSeries({len(self)} tiles, bands={self.bands}, "
            f"dtype={self.dtype!r}{nodata}, {self.grid})"
        )

    def __len__(self) -> int:
        return len(self.tiles)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RasterSeries):
            return NotImplemented
        columns = ["tile_x", "tile_y", "path"]
        same_nodata = self.nodata == other.nodata or (
            None not in (self.nodata, other.nodata)
            and math.isnan(self.nodata)
            and math.isnan(other.nodata)
        )
        return (
            self.grid == other.grid
            and self.bands == other.bands
            and self.dtype == other.dtype
            and same_nodata
            and set(self.tiles[columns].itertuples(index=False, name=None))
            == set(other.tiles[columns].itertuples(index=False, name=None))
        )

    # the tiles are a DataFrame, which can change
    __hash__ = None

    @property
    def crs(self) -> pyproj.CRS:
        """Coordinate reference system of the tiles."""
        return self.grid.crs

    @property
    def bounds(self) -> Bounds:
        """``(xmin, ymin, xmax, ymax)`` of all the tiles."""
        return tuple(self.tiles.total_bounds.tolist())

    # --- files ----------------------------------------------------------

    @classmethod
    def from_folder(
        cls,
        folder: str | Path,
        pattern: str = "*.tif",
        bands: list[str] | None = None,
    ) -> Self:
        """Make a series from the GeoTIFF files of a folder.

        The position of a tile is read in its header, not in its name.

        Parameters
        ----------
        folder : str or pathlib.Path
            The folder.
        pattern : str, default "*.tif"
            Files to read, ``"**/*.tif"`` for the subfolders too.
        bands : list of str, optional
            Names of the bands, ``band_1``, ``band_2``... by default.

        Returns
        -------
        RasterSeries

        Raises
        ------
        ValueError
            If a file is not a GeoTIFF with internal tiles, or does not have the
            same grid, bands or type of pixels as the others.
        """
        folder = Path(folder)
        if not folder.is_dir():
            raise NotADirectoryError(f"no folder {folder}")
        paths = sorted(
            path
            for path in folder.glob(pattern)
            if path.is_file() and not path.name.startswith(".")
        )
        if not paths:
            raise FileNotFoundError(f"no file {pattern} in {folder}")
        files = _reader.open_files(paths)
        for name, value in {
            "projection": lambda f: f.crs,
            "resolution": lambda f: float(f"{f.resolution:.9g}"),
            "size": lambda f: (f.width, f.height),
            "number of bands": lambda f: f.count,
            "type of pixels": lambda f: f.dtype.name,
            "nodata value": lambda f: str(f.nodata),
        }.items():
            _check_same(files, name, value)

        first = files[0]
        if first.width != first.height:
            raise ValueError(
                f"the tiles are not squares: {first.width} x {first.height} pixels"
            )
        left = np.array([f.origin[0] for f in files])
        top = np.array([f.origin[1] for f in files])
        origin = (left.min(), top.max())
        grid = Grid(first.crs, origin, first.resolution, first.width)
        side = grid.resolution * grid.tile_size
        x, y = (left - origin[0]) / side, (origin[1] - top) / side
        tile_x, tile_y = np.rint(x), np.rint(y)
        shift = np.maximum(np.abs(x - tile_x), np.abs(y - tile_y)) * grid.tile_size
        if (shift > _TOLERANCE).any():
            i = int(shift.argmax())
            raise ValueError(
                f"{Path(files[i].path).name} is not aligned with the other tiles "
                f"({shift[i]:.3g} pixels)"
            )
        tile_x, tile_y = tile_x.astype("int64"), tile_y.astype("int64")
        tiles = gpd.GeoDataFrame(
            {
                "tile_x": pd.array(tile_x, dtype="int64[pyarrow]"),
                "tile_y": pd.array(tile_y, dtype="int64[pyarrow]"),
                "path": [f.path for f in files],
            },
            geometry=grid._boxes(tile_x, tile_y),
            crs=grid.crs,
        ).sort_values(["tile_y", "tile_x"], ignore_index=True)
        if bands is None:
            bands = [f"band_{i + 1}" for i in range(first.count)]
        elif len(bands) != first.count:
            raise ValueError(f"{len(bands)} names for {first.count} bands")
        series = cls(grid, tiles, bands, first.dtype.name, first.nodata)
        logger.info("%s: %s", folder.name, series)
        return series

    def to_parquet(self, path: str | Path) -> None:
        """Save the index of the tiles, without the pixels, in a GeoParquet file.

        The paths of the tiles are written relative to the folder of the index:
        the files can be moved or copied together.
        """
        path = Path(path).absolute()
        tiles = self.tiles.assign(
            path=[_relative(tile, path.parent) for tile in self.tiles["path"]]
        )
        metadata = {
            "version": INDEX_VERSION,
            "origin": self.grid.origin,
            "resolution": self.grid.resolution,
            "tile_size": self.grid.tile_size,
            "bands": self.bands,
            "dtype": self.dtype,
            # as text: JSON has no NaN
            "nodata": None if self.nodata is None else repr(float(self.nodata)),
        }
        buffer = BytesIO()
        tiles.to_parquet(buffer, index=False)
        table = pq.read_table(buffer)
        table = table.replace_schema_metadata(
            {**table.schema.metadata, METADATA_KEY: json.dumps(metadata).encode()}
        )
        pq.write_table(table, path)

    @classmethod
    def from_parquet(cls, path: str | Path) -> Self:
        """Read an index saved with ``to_parquet``.

        The files of the tiles are not opened.
        """
        path = Path(path).absolute()
        metadata = (pq.read_schema(path).metadata or {}).get(METADATA_KEY)
        if metadata is None:
            raise ValueError(f"{path.name} was not written by RasterSeries.to_parquet")
        metadata = json.loads(metadata)
        if metadata["version"] > INDEX_VERSION:
            raise ValueError(
                f"{path.name} was written by a later version of rasterhelpers"
            )
        tiles = gpd.read_parquet(path)
        tiles["path"] = [os.path.normpath(path.parent / tile) for tile in tiles["path"]]
        tiles = tiles.astype({"tile_x": "int64[pyarrow]", "tile_y": "int64[pyarrow]"})
        nodata = metadata["nodata"]
        return cls(
            Grid(
                tiles.crs,
                tuple(metadata["origin"]),
                metadata["resolution"],
                metadata["tile_size"],
            ),
            tiles,
            metadata["bands"],
            metadata["dtype"],
            None if nodata is None else float(nodata),
        )

    # --- pixels ---------------------------------------------------------

    def sample(
        self,
        points: gpd.GeoSeries | gpd.GeoDataFrame,
        bands: list[str] | None = None,
    ) -> pd.DataFrame:
        """Value of the pixel under each point.

        Each block of the files is read once: give all the points in one call.

        Parameters
        ----------
        points : geopandas.GeoSeries or geopandas.GeoDataFrame
            Points, in any CRS.
        bands : list of str, optional
            Bands to read, all by default.

        Returns
        -------
        pandas.DataFrame
            A column by band, with the index of the points. The values are empty
            for the points without data: out of the tiles, on pixels without data
            or without coordinates. Their number is logged.
        """
        names, selected = self._select(bands)
        tile_x, tile_y, row, col, known = self.grid._locate(points)
        values = np.zeros((len(selected), len(points)), dtype=self.dtype)
        valid = np.zeros(len(points), dtype=bool)

        tile = np.where(known, self._find(tile_x, tile_y), -1)
        order = np.flatnonzero(tile >= 0)
        if len(order):
            used, file = np.unique(tile[order], return_inverse=True)
            files = self._open(used)
            block_width = np.array([f.block_width for f in files])[file]
            block_height = np.array([f.block_height for f in files])[file]
            row, col = row[order], col[order]
            blocks = pd.DataFrame(
                {
                    "file": file,
                    "block_y": row // block_height,
                    "block_x": col // block_width,
                }
            )
            # the points of a block follow each other
            group = blocks.groupby(list(blocks), sort=True).ngroup().to_numpy()
            by_block = np.argsort(group, kind="stable")
            starts = np.flatnonzero(np.diff(group[by_block], prepend=-1))
            ends = np.append(starts[1:], len(by_block))
            blocks = blocks.iloc[by_block[starts]]
            row, col = (row % block_height)[by_block], (col % block_width)[by_block]
            order = order[by_block]
            # a turn by block, not by point
            for i, data, data_valid in _reader.read_blocks(
                files, *(blocks[c].to_numpy() for c in ("file", "block_x", "block_y"))
            ):
                part = slice(starts[i], ends[i])
                pixels = row[part], col[part]
                values[:, order[part]] = data[selected][:, *pixels]
                valid[order[part]] = data_valid[pixels]

        logger.info(
            "sample: %d points, %d out of the tiles, %d on pixels without data",
            len(points),
            (tile < 0).sum(),
            (~valid & (tile >= 0)).sum(),
        )
        return pd.DataFrame(
            {
                name: pd.array(
                    pa.array(band, mask=_empty(band, valid)),
                    dtype=pd.ArrowDtype(pa.from_numpy_dtype(band.dtype)),
                )
                for name, band in zip(names, values, strict=True)
            },
            index=points.index,
        )

    def read(
        self,
        area,
        margin: float = 0,
        bands: list[str] | None = None,
        factor: int = 1,
        max_pixels: int | None = 100_000_000,
    ) -> Raster:
        """Image of an area, which can cover several tiles.

        Parameters
        ----------
        area : tuple, shapely polygon, GeoSeries or GeoDataFrame
            Bounds ``(xmin, ymin, xmax, ymax)`` or a polygon in the CRS of the
            series, or polygons in any CRS. The image covers their bounds; with
            polygons, ``valid`` is False outside of them, but ``data`` still has
            all the pixels.
        margin : float, default 0
            Distance added around the bounds, in the unit of the CRS. The
            polygons are not widened.
        bands : list of str, optional
            Bands to read, all by default.
        factor : int, default 1
            Average squares of ``factor`` pixels: 4 to read an image of 5 cm at
            20 cm. The averages leave out the pixels without data. The squares are
            the same for all the areas. Not for codes, such as land cover.
        max_pixels : int or None, default 100_000_000
            Largest number of pixels to read, before the average; None for no
            limit.

        Returns
        -------
        Raster

        Raises
        ------
        ValueError
            If the area is larger than ``max_pixels``.
        """
        names, selected = self._select(bands)
        margin = check_margin(margin)
        if factor != int(factor) or factor < 1:
            raise ValueError(f"factor is a number of pixels, not {factor}")
        factor = int(factor)
        polygon, bounds = area_geometry(area, self.crs)
        if polygon is not None and polygon.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError(f"the area is not a polygon, but a {polygon.geom_type}")
        window = self.grid._window(bounds, margin, factor)
        first_row, first_col, height, width = window
        if max_pixels is not None and height * width > max_pixels:
            raise ValueError(
                f"{width} x {height} pixels to read, more than max_pixels "
                f"({max_pixels}): read a smaller area, or change max_pixels"
            )

        fill = _reader.as_dtype(self.nodata, np.dtype(self.dtype))
        fill = 0 if fill is None else fill
        data = np.full((len(selected), height, width), fill, dtype=self.dtype)
        valid = np.zeros((height, width), dtype=bool)
        self._fill(window, selected, data, valid)

        if factor > 1:
            data, valid = reduce(data, valid, factor, fill)
        resolution = self.grid.resolution
        origin = (
            self.grid.origin[0] + first_col * resolution,
            self.grid.origin[1] - first_row * resolution,
        )
        if polygon is not None:
            valid &= inside(polygon, origin, resolution * factor, valid.shape)
        return Raster(data, valid, self.crs, origin, resolution * factor, names)

    def _fill(self, window, selected, data: np.ndarray, valid: np.ndarray) -> None:
        """Copy the pixels of a window of the grid in arrays."""
        first_row, first_col, height, width = window
        size = self.grid.tile_size
        tile_y, tile_x = np.meshgrid(
            np.arange(first_row // size, (first_row + height - 1) // size + 1),
            np.arange(first_col // size, (first_col + width - 1) // size + 1),
            indexing="ij",
        )
        tile = self._find(tile_x.ravel(), tile_y.ravel())
        found = tile >= 0
        logger.log(
            logging.DEBUG if found.all() else logging.INFO,
            "read: %d x %d pixels, %d tiles, %d missing",
            width,
            height,
            len(tile),
            (~found).sum(),
        )
        if not found.any():
            return
        files = self._open(tile[found])
        # position of the tiles in the window
        tops = tile_y.ravel()[found] * size - first_row
        lefts = tile_x.ravel()[found] * size - first_col

        parts = []
        for i, (file, top, left) in enumerate(zip(files, tops, lefts, strict=True)):
            block_y, block_x = np.meshgrid(
                np.arange(
                    max(-top, 0) // file.block_height,
                    (min(height - top, size) - 1) // file.block_height + 1,
                ),
                np.arange(
                    max(-left, 0) // file.block_width,
                    (min(width - left, size) - 1) // file.block_width + 1,
                ),
                indexing="ij",
            )
            parts.append((np.full(block_y.size, i), block_x.ravel(), block_y.ravel()))
        number, block_x, block_y = (np.concatenate(p) for p in zip(*parts, strict=True))

        for i, pixels, pixels_valid in _reader.read_blocks(
            files, number, block_x, block_y
        ):
            file, top, left = files[number[i]], tops[number[i]], lefts[number[i]]
            # of the block in the window; the last blocks go past the tile
            row = top + block_y[i] * file.block_height
            col = left + block_x[i] * file.block_width
            row_start, col_start = max(row, 0), max(col, 0)
            row_end = min(row + file.block_height, top + size, height)
            col_end = min(col + file.block_width, left + size, width)
            target = slice(row_start, row_end), slice(col_start, col_end)
            source = (
                slice(row_start - row, row_end - row),
                slice(col_start - col, col_end - col),
            )
            for band, position in enumerate(selected):
                data[band][target] = pixels[position][source]
            valid[target] = pixels_valid[source]

    # --- helpers --------------------------------------------------------

    @cached_property
    def _index(self) -> pd.MultiIndex:
        return pd.MultiIndex.from_arrays(
            [
                self.tiles["tile_x"].to_numpy(dtype="int64"),
                self.tiles["tile_y"].to_numpy(dtype="int64"),
            ]
        )

    def _find(self, tile_x: np.ndarray, tile_y: np.ndarray) -> np.ndarray:
        """Position of tiles in ``tiles``, -1 when there is no file."""
        # few different tiles, even for millions of points
        code, pairs = pd.MultiIndex.from_arrays([tile_x, tile_y]).factorize()
        return self._index.get_indexer(pairs)[code]

    def _open(self, positions: np.ndarray) -> list[_reader.TiffFile]:
        """Open tiles, and check that they are still those of the series."""
        files = _reader.open_files(self.tiles["path"].iloc[positions].tolist())
        size = self.grid.tile_size
        for file in files:
            if (file.width, file.height, file.count, file.dtype.name) != (
                size,
                size,
                len(self.bands),
                self.dtype,
            ):
                raise ValueError(
                    f"{Path(file.path).name} has changed: {file.width} x "
                    f"{file.height} pixels, {file.count} bands, {file.dtype.name}"
                )
        return files

    def _select(self, bands: list[str] | None) -> tuple[list[str], list[int]]:
        """Names and positions of bands."""
        if bands is None:
            bands = self.bands
        names = [bands] if isinstance(bands, str) else list(bands)
        unknown = [name for name in names if name not in self.bands]
        if unknown or not names:
            raise ValueError(f"no bands {unknown}, the bands are {self.bands}")
        return names, [self.bands.index(name) for name in names]


def _check_same(files: list[_reader.TiffFile], name: str, value) -> None:
    """Raise an error on the first file which is not like most of the others."""
    values = [value(file) for file in files]
    expected, _ = Counter(values).most_common(1)[0]
    for file, found in zip(files, values, strict=True):
        if found != expected:
            raise ValueError(
                f"{Path(file.path).name} does not have the {name} of the other "
                f"files: {found}, not {expected}"
            )


def _relative(path: str, folder: Path) -> str:
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:  # another drive, on Windows
        return Path(path).as_posix()


def _empty(band: np.ndarray, valid: np.ndarray) -> np.ndarray:
    return ~valid | np.isnan(band) if band.dtype.kind == "f" else ~valid
