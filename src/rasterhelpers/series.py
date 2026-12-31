import hashlib
import json
import logging
import math
import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from typing import Any, Self

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyproj
import shapely

from . import _layout, _plan, _reader, _stats, _terrain
from ._pixels import inside, reduce
from .grid import (
    Bounds,
    Grid,
    buffered_area,
    check_margin,
    crs_name,
    polygon_area,
)
from .group import Group, make_images, map_group, polygon_windows, zonal_group
from .model import Model, unique
from .raster import Raster
from .sun import check_times, north, sun_position

logger = logging.getLogger(__name__)

# key of the schema metadata of the index file, and version of its content
METADATA_KEY = b"rasterhelpers"
INDEX_VERSION = 1

_COLUMNS = ["tile_x", "tile_y", "path", "geometry"]
# distance, in pixels, between a tile and the grid
_TOLERANCE = 0.01
# largest image of the surface around points, in pixels
_MAX_SURFACE = 100_000_000
# largest rectangle of tiles where their files are found in a table
_MAX_LOOKUP = 10_000_000
# pixel without data in the files of segment_to_folder
_NO_CLASS = 255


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
        points: gpd.GeoSeries | gpd.GeoDataFrame | pd.DataFrame,
        bands: list[str] | None = None,
    ) -> pd.DataFrame:
        """Value of the pixel under each point.

        Each block of the files is read once: give all the points in one call.

        Parameters
        ----------
        points : geopandas.GeoSeries, geopandas.GeoDataFrame or pandas.DataFrame
            Points, in any CRS; or their coordinates in the CRS of the series, in the
            columns ``x`` and ``y``: much faster for millions of points.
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
            # number of the block of each point, sorted by file, row and column
            block_y, block_x = row // block_height, col // block_width
            wide, high = int(block_x.max()) + 1, int(block_y.max()) + 1
            key = (file * high + block_y) * wide + block_x
            count = len(used) * high * wide
            if count <= 1 << 16:
                # sorted without comparisons
                key = key.astype("uint16")
            # the points of a block follow each other
            by_block = np.argsort(key, kind="stable")
            starts = np.flatnonzero(np.diff(key[by_block].astype("int64"), prepend=-1))
            ends = np.append(starts[1:], len(by_block))
            first = by_block[starts]
            blocks = file[first], block_x[first], block_y[first]
            row, col = (row % block_height)[by_block], (col % block_width)[by_block]
            order = order[by_block]
            # a turn by block, not by point
            for i, data, data_valid in _reader.read_blocks(files, *blocks):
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
            the same for all the areas. Not for codes, such as land cover. With 2, 4
            or 8, the JPEG images are averaged while they are decoded: several times
            faster, and at most a few levels away from the mean of the pixels.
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
        factor = _check_factor(factor)
        polygon, bounds = polygon_area(area, self.crs)
        window = self.grid._window(bounds, margin, factor)
        first_row, first_col, height, width = window
        if max_pixels is not None and height * width > max_pixels:
            raise ValueError(
                f"{width} x {height} pixels to read, more than max_pixels "
                f"({max_pixels}): read a smaller area, or change max_pixels"
            )

        windows = np.array([window], dtype="int64")
        tiles, files = self._window_tiles(windows)
        blocks = _plan.window_blocks(windows, self.grid.tile_size, tiles, files)
        return self._image(
            windows[0],
            blocks,
            files,
            self._read_blocks(blocks, files, _reader.decoded_factor(files, factor)),
            polygon,
            (names, selected),
            factor,
        )

    # --- many polygons --------------------------------------------------

    def groups(
        self,
        polygons: gpd.GeoSeries | gpd.GeoDataFrame,
        margin: float = 0,
        bands: list[str] | None = None,
        factor: int = 1,
        max_pixels: int = 25_000_000,
        group_bytes: int = 200_000_000,
    ) -> list[Group]:
        """Share polygons in groups of neighbors, to read their images.

        Nothing is read here but headers. ``map`` is simpler when a function gives
        the result of an image.

        Parameters
        ----------
        polygons : geopandas.GeoSeries or geopandas.GeoDataFrame
            Polygons, in any CRS. The missing and empty ones are left out.
        margin, bands, factor
            As in ``read``: each image is the same as with ``read``.
        max_pixels : int, default 25_000_000
            Largest number of pixels of an image, before the average and without
            the margin. A larger
            polygon, such as a very long street, is cut in square pieces: the
            valid pixels of the pieces are those of the polygon, each once.
        group_bytes : int, default 200_000_000
            Largest size in memory of the blocks of a group. Smaller groups need
            less memory, but the blocks on their edges are read more often.

        Returns
        -------
        list of Group
            The groups follow each other in space.
        """
        shapes = _stats.check_polygons(polygons, self.crs)
        selection = self._select(bands)
        margin, factor = check_margin(margin), _check_factor(factor)
        if max_pixels < factor**2 or group_bytes < 1:
            raise ValueError("max_pixels and group_bytes are too small")
        positions, pieces, images, windows = make_images(
            self, shapes, margin, factor, max_pixels
        )
        if not len(windows):
            return []
        tiles, files = self._window_tiles(windows)
        blocks = _plan.window_blocks(windows, self.grid.tile_size, tiles, files)
        centers = windows[:, :2] + windows[:, 2:] / 2
        labels = polygons.index
        groups = [
            Group(
                self,
                labels.take(positions[items]).tolist(),
                pieces[items].tolist(),
                positions[items],
                images[items],
                windows[items],
                selection,
                factor,
            )
            for items in _plan.bisect(centers, blocks, group_bytes)
        ]
        logger.info(
            "groups: %d polygons, %d images, %d groups, %d polygons cut",
            len(shapes),
            len(windows),
            len(groups),
            len(np.unique(positions[pieces > 0])),
        )
        return groups

    def map(
        self,
        polygons: gpd.GeoSeries | gpd.GeoDataFrame,
        function: Callable[[Raster], Any],
        margin: float = 0,
        bands: list[str] | None = None,
        factor: int = 1,
        max_pixels: int = 25_000_000,
        group_bytes: int = 200_000_000,
        workers: int = 4,
        executor: Executor | None = None,
    ) -> pd.DataFrame:
        """Result of a function on the image of each polygon.

        The images are read by groups of neighbors (see ``groups``), several groups
        at the same time.

        Parameters
        ----------
        polygons : geopandas.GeoSeries or geopandas.GeoDataFrame
            Polygons, in any CRS.
        function : callable
            Gets a ``Raster`` and returns a dict (a column by key) or a value. It is
            called in several threads: it must not change shared objects.
        margin, bands, factor, max_pixels, group_bytes
            As in ``groups``.
        workers : int, default 4
            Number of threads. The memory needed is about ``group_bytes`` and an
            image for each.
        executor : concurrent.futures.Executor, optional
            Used in place of the threads, such as a ``ProcessPoolExecutor`` when
            the function is mostly Python code. The function must then be in a
            module, and the processes must not be started with ``fork``.

        Returns
        -------
        pandas.DataFrame
            In the order of the polygons and with their index: the column ``piece``
            and those of the function (``value`` when it does not return a dict). A
            polygon cut in pieces (see ``max_pixels``) has a row by piece. The
            function is not called for the images without valid pixel, whose row is
            empty.
        """
        groups = self.groups(polygons, margin, bands, factor, max_pixels, group_bytes)
        tasks = [(group, function) for group in groups]
        results = [
            r for part in _plan.run(map_group, tasks, workers, executor) for r in part
        ]
        # the missing polygons, and those which are large and out of the tiles
        missing = np.ones(len(polygons), dtype=bool)
        missing[[position for position, *_ in results]] = False
        results += [(i, 0, False, None) for i in np.flatnonzero(missing).tolist()]
        results.sort(key=lambda result: result[:2])
        logger.info(
            "map: %d polygons, %d images without data",
            len(polygons),
            sum(not called for _, _, called, _ in results),
        )
        return _results_table(results, polygons.index)

    def zonal(
        self,
        polygons: gpd.GeoSeries | gpd.GeoDataFrame,
        functions: Sequence[str] = _stats.DEFAULT,
        bands: list[str] | None = None,
        group_bytes: int = 200_000_000,
        workers: int = 4,
        executor: Executor | None = None,
    ) -> pd.DataFrame:
        """Statistics of the valid pixels in each polygon.

        The polygons may have any size: no image is made, the statistics are
        computed block by block. Only the median keeps the pixels of the polygons
        of a group in memory.

        Parameters
        ----------
        polygons : geopandas.GeoSeries or geopandas.GeoDataFrame
            Polygons, in any CRS. They may overlap. A pixel is in a polygon when its
            center is.
        functions : sequence of str
            Among ``count``, ``sum``, ``mean``, ``std`` (of the population),
            ``min``, ``median`` and ``max``.
        bands : list of str, optional
            Bands to read, all by default.
        group_bytes, workers, executor
            As in ``map``.

        Returns
        -------
        pandas.DataFrame
            Columns such as ``red_mean``, with the index of the polygons; empty
            for the polygons without valid pixel, but for the count.
        """
        functions = _stats.check_functions(functions)
        names, selected = self._select(bands)
        shapes = _stats.check_polygons(polygons, self.crs)
        known = np.flatnonzero(shapes != None)  # noqa: E711
        rows = [
            [0 if name == "count" else None for _ in names for name in functions]
            for _ in shapes
        ]
        if len(known):
            bounds = shapely.bounds(shapes[known])
            windows = polygon_windows(self.grid, shapes[known])
            tiles, files = self._window_tiles(windows)
            blocks, _ = _plan.polygon_blocks(shapes[known], self.grid, tiles, files)
            centers = (bounds[:, :2] + bounds[:, 2:]) / 2
            tasks = [
                (self, known[items], shapes[known[items]], functions, selected)
                for items in _plan.bisect(centers, blocks, group_bytes)
            ]
            for positions, found in _plan.run(zonal_group, tasks, workers, executor):
                for position, row in zip(positions.tolist(), found, strict=True):
                    rows[position] = row
        return _stats.table(rows, _stats.names(names, functions), polygons.index)

    # --- windows and models ---------------------------------------------

    def windows(
        self,
        area,
        size: int,
        overlap: int = 0,
        factor: int = 1,
        layout: str = "grid",
        buffer: float = 0,
    ) -> gpd.GeoDataFrame:
        """Square windows which cover an area, for computations on images of a fixed
        size.

        The windows are polygons: give them to ``map`` or ``groups`` with the same
        ``factor``, and the images have exactly ``size`` pixels on each side.

        Parameters
        ----------
        area : tuple, shapely polygon, GeoSeries or GeoDataFrame
            Bounds or a polygon in the CRS of the series, or polygons in any CRS.
        size : int
            Side of the images, in pixels after the average.
        overlap : int, default 0
            Pixels shared by two neighbor windows, an even number.
        factor : int, default 1
            As in ``read``.
        layout : str, default "grid"
            ``"grid"``: the windows are the same for all the areas; those whose core
            is out of the area are left out. ``"bands"``: fewer windows for a long or
            scattered area, such as the surroundings of streets. They are in bands,
            each one placed where the area begins; they change with the area.
        buffer : float, default 0
            Distance added around the area, in the unit of the CRS of the series. The
            geometries may then be lines or points.

        Returns
        -------
        geopandas.GeoDataFrame
            The windows, and in ``core`` the same squares without half of the overlap:
            the cores cover the area once, though in bands some may share a few pixels
            when ``size - overlap`` has few divisors.
        """
        if layout not in ("grid", "bands"):
            raise ValueError(f'layout is "grid" or "bands", not {layout!r}')
        factor = _check_factor(factor)
        if size != int(size) or size < 1:
            raise ValueError(f"size is a number of pixels, not {size}")
        if overlap != int(overlap) or overlap % 2 or not 0 <= overlap < size:
            raise ValueError(
                f"overlap is an even number of pixels, less than size, not {overlap}"
            )
        polygon, bounds = buffered_area(area, self.crs, buffer)
        row, col, height, width = (
            value // factor for value in self.grid._window(bounds, 0, factor)
        )
        step = int(size - overlap)
        resolution = self.grid.resolution * factor
        if layout == "bands":
            cell = _layout.cell_size(step)
            shape = -(-height // cell), -(-width // cell)
            if polygon is None:
                cells = np.ones(shape, dtype=bool)
            else:
                x, y = self.grid.origin
                corner = x + col * resolution, y - row * resolution
                cells = _layout.touched_cells(polygon, corner, cell * resolution, shape)
            rows, cols = _layout.bands(cells, step // cell)
            rows, cols = row + rows * cell, col + cols * cell
        else:
            rows, cols = np.meshgrid(
                np.arange(row // step, (row + height - 1) // step + 1),
                np.arange(col // step, (col + width - 1) // step + 1),
                indexing="ij",
            )
            rows, cols = rows.ravel() * step, cols.ravel() * step

        def squares(border: int) -> np.ndarray:
            x, y = self.grid.origin
            return shapely.box(
                x + (cols - border) * resolution,
                y - (rows + step + border) * resolution,
                x + (cols + step + border) * resolution,
                y - (rows - border) * resolution,
            )

        core = squares(0)
        windows = gpd.GeoDataFrame(
            {"core": gpd.GeoSeries(core, crs=self.crs)},
            geometry=squares(int(overlap) // 2),
            crs=self.crs,
        )
        if polygon is not None and layout == "grid":
            shapely.prepare(polygon)
            windows = windows[shapely.intersects(polygon, core)]
        return windows.reset_index(drop=True)

    def segment(
        self,
        model: Model,
        area,
        bands: list[str] | None = None,
        overlap: int = 128,
        max_pixels: int | None = 100_000_000,
        workers: int = 4,
        layout: str = "grid",
    ) -> Raster:
        """Class of each pixel of an area, such as the land cover, with a model.

        Parameters
        ----------
        model : Model
            Its output is a score by class and pixel: (1, classes, rows, columns).
        area : tuple, shapely polygon, GeoSeries or GeoDataFrame
            As in ``read``. It may be much larger than the images of the model.
        bands : list of str, optional
            Bands for the model, in its order, all by default.
        overlap : int, default 128
            Pixels shared by two neighbor windows (see ``windows``). A model is less
            sure near the edges of an image: the class of a pixel comes from the
            window which has it in its core.
        max_pixels : int or None, default 100_000_000
            Largest number of pixels of the result, None for no limit.
        workers : int, default 4
            Number of threads, which read the images and use the model.
        layout : str, default "grid"
            Where the windows are, see ``windows``: ``"bands"`` for fewer windows
            around streets.

        Returns
        -------
        Raster
            At the resolution of the model, with a band ``class`` of type ``uint8``:
            positions in ``model.classes``.
        """
        factor = self._model_factor(model)
        polygon, bounds = polygon_area(area, self.crs)
        window = self.grid._window(bounds, 0, factor)
        height, width = window[2] // factor, window[3] // factor
        if max_pixels is not None and height * width > max_pixels:
            raise ValueError(
                f"{width} x {height} pixels to compute, more than max_pixels "
                f"({max_pixels}): use a smaller area, or change max_pixels"
            )
        if len(model.classes) > 256:
            raise ValueError("a model has 256 classes or less")
        windows = self._model_windows(model, area, overlap, layout)
        found = self._codes(model, windows, bands, overlap, workers)
        return self._cover(found.values(), polygon, window, factor)

    def _codes(self, model, windows, bands, overlap, workers) -> dict[int, tuple]:
        """Corner, classes and mask of the cores of windows, by position; without the
        windows which have no data."""

        def compute(image: Raster) -> tuple:
            return model._codes(image, int(overlap) // 2)

        factor = self._model_factor(model)
        return self._on_windows(windows, compute, bands, factor, workers)

    def _cover(
        self,
        parts: Iterable[tuple],
        polygon: shapely.Geometry | None,
        window: tuple[int, int, int, int],
        factor: int,
    ) -> Raster:
        """Classes of a window of the grid, from the cores of _codes."""
        row, col, height, width = window
        height, width = height // factor, width // factor
        resolution = self.grid.resolution * factor
        left = self.grid.origin[0] + col * self.grid.resolution
        top = self.grid.origin[1] - row * self.grid.resolution
        codes = np.zeros((1, height, width), dtype="uint8")
        valid = np.zeros((height, width), dtype=bool)

        for (x, y), found, known in parts:
            # of the core in the result
            first_row = round((top - y) / resolution)
            first_col = round((x - left) / resolution)
            rows = slice(max(first_row, 0), max(first_row + found.shape[0], 0))
            cols = slice(max(first_col, 0), max(first_col + found.shape[1], 0))
            target = codes[0, rows, cols]
            source = (
                slice(rows.start - first_row, rows.start - first_row + target.shape[0]),
                slice(cols.start - first_col, cols.start - first_col + target.shape[1]),
            )
            target[:] = found[source]
            valid[rows, cols] = known[source]
        if polygon is not None:
            valid &= inside(polygon, (left, top), resolution, valid.shape)
        return Raster(codes, valid, self.crs, (left, top), resolution, ["class"])

    def segment_to_folder(
        self,
        model: Model,
        folder: str | Path,
        area,
        bands: list[str] | None = None,
        overlap: int = 128,
        tile_size: int = 5000,
        workers: int = 4,
        layout: str = "grid",
    ) -> Self:
        """Class of each pixel of an area of any size, written in a folder of tiles.

        The same classes as ``segment``, computed once and read as many times as
        needed, as any other series. A tile is written when it is complete: called
        again after an interruption, only the missing tiles are computed.

        Parameters
        ----------
        model : Model
            See ``segment``, with 255 classes or less.
        folder : str or pathlib.Path
            Created if needed. It also gets ``segment.json``: the classes and the
            arguments of the call. It must be the same call to go on in a folder.
        area : tuple, shapely polygon, GeoSeries or GeoDataFrame
            As in ``segment``. The pixels out of it have no data, and are not
            computed far from it: give the surroundings of the streets rather than
            the bounds of a city.
        bands, overlap, workers, layout
            See ``segment``.
        tile_size : int, default 5000
            Side of the tiles, in pixels of the model.

        Returns
        -------
        RasterSeries
            With a band ``class`` of type ``uint8``: positions in ``model.classes``.
            255 is the value without data in the files.

        Raises
        ------
        ValueError
            If the folder has the tiles of another call, or if the area has no data.
        """
        if tile_size != int(tile_size) or tile_size < 1:
            raise ValueError(f"tile_size is a number of pixels, not {tile_size}")
        if len(model.classes) > _NO_CLASS:
            raise ValueError(f"a model has {_NO_CLASS} classes or less")
        names, _ = self._select(bands)
        size = int(tile_size)
        factor = self._model_factor(model)
        polygon, bounds = polygon_area(area, self.crs)
        shape = shapely.box(*bounds) if polygon is None else polygon
        call = {
            "model": Path(model.path).name,
            "classes": model.classes,
            "mean": np.asarray(model.mean, dtype="float64").tolist(),
            "std": np.asarray(model.std, dtype="float64").tolist(),
            "bands": names,
            "overlap": int(overlap),
            "tile_size": size,
            "resolution": self.grid.resolution * factor,
            "origin": list(self.grid.origin),
            "crs": crs_name(self.crs),
            "area": hashlib.sha256(shapely.normalize(shape).wkb).hexdigest(),
            "layout": layout,
        }
        # placed on the whole area, not tile by tile: a window may be in two tiles
        windows = self._model_windows(model, area, overlap, layout)
        folder = Path(folder)
        _check_call(folder, call)

        side = size * factor * self.grid.resolution
        row, col, height, width = self.grid._window(bounds, 0, size * factor)
        rows, cols = np.meshgrid(
            np.arange(row, row + height, size * factor),
            np.arange(col, col + width, size * factor),
            indexing="ij",
        )
        left = self.grid.origin[0] + cols.ravel() * self.grid.resolution
        top = self.grid.origin[1] - rows.ravel() * self.grid.resolution
        boxes = shapely.box(left, top - side, left + side, top)
        # of a polygon, the part in each tile: a tile it only touches has no area
        parts = shapely.intersection(boxes, shape)
        kept = np.flatnonzero(shapely.area(parts) > 0)
        logger.info("segment_to_folder: %d tiles in the area", len(kept))
        paths = [folder / f"class_{left[i]:.10g}_{top[i]:.10g}.tif" for i in kept]
        todo = [not path.exists() for path in paths]
        # windows of the tiles to write; those which only touch a tile are not of it
        gap = self.grid.resolution / 4
        inner = shapely.box(left + gap, top - side + gap, left + side - gap, top - gap)
        tree = shapely.STRtree(windows["core"].to_numpy())
        needed = {
            n: np.sort(tree.query(inner[i], predicate="intersects"))
            for n, i in enumerate(kept)
            if todo[n]
        }
        uses = np.zeros(len(windows), dtype="int64")
        for positions in needed.values():
            uses[positions] += 1
        # classes of the windows which the next tiles need too
        held: dict[int, tuple | None] = {}
        written = len(paths) - len(needed)
        for n, positions in needed.items():
            i, path, number = kept[n], paths[n], n + 1
            new = np.array([p for p in positions.tolist() if p not in held], dtype=int)
            if len(new):
                some = windows.iloc[new].reset_index(drop=True)
                result = self._codes(model, some, bands, overlap, workers)
                held |= {p: result.get(j) for j, p in enumerate(new.tolist())}
            used = [held[p] for p in positions.tolist() if held[p] is not None]
            uses[positions] -= 1
            for p in positions[uses[positions] == 0].tolist():
                del held[p]
            part = parts[i]
            if part.geom_type == "GeometryCollection":
                # a side of the polygon along the edge of the tile
                pieces = shapely.get_parts(part)
                part = shapely.union_all(pieces[shapely.area(pieces) > 0])
            window = self.grid._window(part.bounds, 0, factor)
            inside_of = None if polygon is None else part
            found = self._cover(used, inside_of, window, factor)
            if not found.valid.any():
                logger.info("%s: no data (%d of %d)", path.name, number, len(kept))
                continue
            y = round((top[i] - found.origin[1]) / found.resolution)
            x = round((found.origin[0] - left[i]) / found.resolution)
            place = slice(y, y + found.shape[0]), slice(x, x + found.shape[1])
            codes = np.zeros((1, size, size), dtype="uint8")
            valid = np.zeros((size, size), dtype=bool)
            codes[0][place], valid[place] = found.data[0], found.valid
            tile = Raster(
                codes, valid, self.crs, (left[i], top[i]), found.resolution, ["class"]
            )
            # an interrupted tile keeps another name
            partial = path.with_suffix(".part")
            tile.to_tiff(partial, nodata=_NO_CLASS)
            partial.replace(path)
            written += 1
            logger.info("%s written (%d of %d)", path.name, number, len(kept))
        if not written:
            raise ValueError("the area has no data")
        return type(self).from_folder(folder, "class_*.tif", ["class"])

    def detect(
        self,
        model: Model,
        area,
        score: float = 0.3,
        bands: list[str] | None = None,
        overlap: int = 64,
        workers: int = 4,
        layout: str = "grid",
    ) -> gpd.GeoDataFrame:
        """Objects of an area, such as cars, with a model.

        Parameters
        ----------
        model : Model
            Its output is that of a YOLO model with upright boxes: ``(1, boxes, 5 +
            classes)`` (versions 5 and 7) or ``(1, 4 + classes, boxes)`` (version 8),
            in pixels.
        area : tuple, shapely polygon, GeoSeries or GeoDataFrame
            As in ``read``: the objects whose center is in the area.
        score : float, default 0.3
            Lowest score of an object, from 0 to 1.
        bands, workers, layout
            As in ``segment``.
        overlap : int, default 64
            Pixels shared by two neighbor windows (see ``windows``): twice the size of
            the largest objects, or they are cut.

        Returns
        -------
        geopandas.GeoDataFrame
            Boxes of the objects, with the columns ``class`` and ``score``. An object
            seen in several windows is given once.
        """
        if not 0 <= score <= 1:
            raise ValueError(f"score is from 0 to 1, not {score}")
        factor = self._model_factor(model)
        windows = self._model_windows(model, area, overlap, layout)

        def compute(image: Raster) -> np.ndarray:
            return model._boxes(image, int(overlap) // 2, score)

        parts = self._on_windows(windows, compute, bands, factor, workers)
        boxes = np.concatenate([np.empty((0, 6)), *parts.values()])
        polygon, bounds = polygon_area(area, self.crs)
        polygon = shapely.box(*bounds) if polygon is None else polygon
        shapely.prepare(polygon)
        x, y = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        boxes = unique(boxes[shapely.intersects_xy(polygon, x, y)])
        names = pa.array(model.classes, pa.string())
        return gpd.GeoDataFrame(
            {
                "class": pd.array(
                    names.take(pa.array(boxes[:, 5].astype("int64"))),
                    dtype=pd.ArrowDtype(pa.string()),
                ),
                "score": pd.array(
                    pa.array(boxes[:, 4].astype("float32")),
                    dtype=pd.ArrowDtype(pa.float32()),
                ),
            },
            geometry=shapely.box(*boxes[:, :4].T),
            crs=self.crs,
        )

    def _model_factor(self, model: Model) -> int:
        """Factor of the average of a model."""
        factor = round(model.resolution / self.grid.resolution)
        if factor < 1 or not math.isclose(
            factor * self.grid.resolution, model.resolution, rel_tol=0.05
        ):
            raise ValueError(
                f"the model needs pixels of {model.resolution}, a multiple of those "
                f"of the series ({self.grid.resolution})"
            )
        return factor

    def _model_windows(
        self, model: Model, area, overlap: int, layout: str
    ) -> gpd.GeoDataFrame:
        factor = self._model_factor(model)
        return self.windows(area, model.image_size, overlap, factor, layout)

    def _on_windows(self, windows, function, bands, factor, workers) -> dict[int, Any]:
        """Results of a function on the windows which have data, by position."""
        side = round(windows.geometry.iloc[0].length / 4 / self.grid.resolution)
        groups = self.groups(windows, 0, bands, factor, max_pixels=side**2)
        tasks = [(group, function) for group in groups]
        found = [r for part in _plan.run(map_group, tasks, workers, None) for r in part]
        results = {position: result for position, _, called, result in found if called}
        logger.info(
            "model: %d windows, %d without data",
            len(windows),
            len(windows) - len(results),
        )
        return results

    # --- blocks ---------------------------------------------------------

    def _window_tiles(self, windows: np.ndarray) -> tuple[tuple, dict]:
        """Tiles of windows which have a file (item, position in the series, tile_x
        and tile_y), and the open files by position."""
        item, tile_x, tile_y = _plan.window_tiles(windows, self.grid.tile_size)
        tile = self._find(tile_x, tile_y)
        found = tile >= 0
        if not found.all():
            logger.info("%d tiles of %d are missing", (~found).sum(), len(tile))
        used = np.unique(tile[found])
        files = dict(zip(used.tolist(), self._open(used), strict=True))
        return (item[found], tile[found], tile_x[found], tile_y[found]), files

    def _read_blocks(
        self,
        blocks: _plan.Blocks,
        files: dict[int, _reader.TiffFile],
        factor: int = 1,
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        positions = {tile: i for i, tile in enumerate(files)}
        number = np.array([positions[tile] for tile in blocks.tile.tolist()], int)
        return _reader.read_blocks(
            list(files.values()), number, blocks.block_x, blocks.block_y, factor
        )

    def _block_window(self, blocks: _plan.Blocks, i: int, files) -> tuple[int, ...]:
        """First row, first column, height and width of a block in the grid. The
        last blocks of a file go past the tile: this part is left out."""
        tile = int(blocks.tile[i])
        file, size = files[tile], self.grid.tile_size
        tile_x, tile_y = self._index[tile]
        top = int(blocks.block_y[i]) * file.block_height
        left = int(blocks.block_x[i]) * file.block_width
        return (
            int(tile_y) * size + top,
            int(tile_x) * size + left,
            min(file.block_height, size - top),
            min(file.block_width, size - left),
        )

    def _image(
        self,
        window: np.ndarray,
        blocks: _plan.Blocks,
        files: dict[int, _reader.TiffFile],
        found: Iterable[tuple[int, np.ndarray, np.ndarray]],
        polygon: shapely.Geometry | None,
        bands: tuple[list[str], list[int]],
        factor: int,
    ) -> Raster:
        """Image of a window, from its blocks: position in ``blocks``, pixels and
        if they have data. The blocks are already averaged when the files allow it."""
        names, selected = bands
        # size of the pixels of the blocks, in pixels of the grid
        decoded = _reader.decoded_factor(files, factor)
        first_row, first_col, height, width = window.tolist()
        fill = _reader.as_dtype(self.nodata, np.dtype(self.dtype))
        fill = 0 if fill is None else fill
        shape = height // decoded, width // decoded
        data = np.full((len(selected), *shape), fill, dtype=self.dtype)
        valid = np.zeros(shape, dtype=bool)
        for i, pixels, pixels_valid in found:
            row, col, rows, cols = self._block_window(blocks, i, files)
            # of the block in the window
            row, col = row - first_row, col - first_col
            top, left = max(row, 0), max(col, 0)
            bottom, right = min(row + rows, height), min(col + cols, width)
            # exact divisions: the window, the tiles and the blocks are multiples
            top, bottom, left, right, row, col = (
                value // decoded for value in (top, bottom, left, right, row, col)
            )
            target = slice(top, bottom), slice(left, right)
            source = slice(top - row, bottom - row), slice(left - col, right - col)
            for band, position in enumerate(selected):
                data[band][target] = pixels[position][source]
            valid[target] = pixels_valid[source]

        if factor > decoded:
            data, valid = reduce(data, valid, factor, fill)
        resolution = self.grid.resolution
        origin = (
            self.grid.origin[0] + first_col * resolution,
            self.grid.origin[1] - first_row * resolution,
        )
        resolution *= factor
        if polygon is not None:
            valid &= inside(polygon, origin, resolution, valid.shape)
        return Raster(data, valid, self.crs, origin, resolution, names)

    # --- helpers --------------------------------------------------------

    @cached_property
    def _index(self) -> pd.MultiIndex:
        return pd.MultiIndex.from_arrays(
            [
                self.tiles["tile_x"].to_numpy(dtype="int64"),
                self.tiles["tile_y"].to_numpy(dtype="int64"),
            ]
        )

    @cached_property
    def _lookup(self) -> tuple[int, int, np.ndarray] | None:
        """First column, first row and position of the tiles in ``tiles`` by row and
        column, -1 without file; None when they are too far apart"""
        x, y = (self.tiles[c].to_numpy(dtype="int64") for c in ("tile_x", "tile_y"))
        if not len(x):
            return None
        left, top = int(x.min()), int(y.min())
        shape = int(y.max()) - top + 1, int(x.max()) - left + 1
        if shape[0] * shape[1] > _MAX_LOOKUP:
            return None
        table = np.full(shape, -1)
        table[y - top, x - left] = np.arange(len(x))
        return left, top, table

    def _find(self, tile_x: np.ndarray, tile_y: np.ndarray) -> np.ndarray:
        """Position of tiles in ``tiles``, -1 when there is no file."""
        if self._lookup is None:
            # few different tiles, even for millions of points
            code, pairs = pd.MultiIndex.from_arrays([tile_x, tile_y]).factorize()
            return self._index.get_indexer(pairs)[code]
        left, top, table = self._lookup
        row, col = tile_y - top, tile_x - left
        there = (row >= 0) & (row < table.shape[0])
        there &= (col >= 0) & (col < table.shape[1])
        res = np.full(len(row), -1)
        res[there] = table[row[there], col[there]]
        return res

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

    # --- obstacles around points -----------------------------------------

    def horizon(
        self,
        points: gpd.GeoSeries | gpd.GeoDataFrame,
        azimuths: Sequence[float],
        ground: Self | None = None,
        height: float = 0,
        distance: float = 500,
        workers: int = 4,
    ) -> pd.DataFrame:
        """Angle of the highest obstacle around points, on a surface model.

        The series has a single band: the altitude of the top of the ground, the
        buildings and the trees, in the unit of the CRS. The trees are opaque, and
        the space under a bridge is full.

        Parameters
        ----------
        points : geopandas.GeoSeries or geopandas.GeoDataFrame
            Points, in any CRS.
        azimuths : sequence of float
            Directions, in degrees from the geographic north, clockwise.
        ground : RasterSeries, optional
            Altitude of the ground, for the altitude of the points; its grid may be
            different. Without it the points are on the surface: on the roofs and on
            the trees. With it, the points under a tree, a bridge or a roof have an
            obstacle of 90 degrees in all the directions.
        height : float, default 0
            Height of the points above the ground.
        distance : float, default 500
            Farthest obstacles, in the unit of the CRS.
        workers : int, default 4
            Number of threads. Each one keeps an image of the surface in memory, of
            up to three times ``distance`` on each side.

        Returns
        -------
        pandas.DataFrame
            Angles above the horizontal, in degrees, with the index of the points and
            a column by azimuth. They are negative above lower surroundings, and
            empty for the points without altitude and the directions without data.

        Notes
        -----
        The surface is read at each pixel near the point, then at steps of 5 % of the
        distance, where the highest pixel of a square of half a step is used. An
        obstacle thinner than 5 % of its distance, such as a wall of 50 cm at 100 m,
        can be missed.
        """
        azimuths = np.asarray(azimuths, dtype="float64")
        if azimuths.ndim != 1 or not np.isfinite(azimuths).all():
            raise ValueError("azimuths is a list of angles, in degrees")

        def compute(around: _Around) -> np.ndarray:
            return around.angles(azimuths)

        values, _ = self._around(
            points, ground, height, distance, workers, compute, len(azimuths)
        )
        return _table(values, azimuths.tolist(), points.index)

    def sunlight(
        self,
        points: gpd.GeoSeries | gpd.GeoDataFrame,
        times: pd.DatetimeIndex,
        ground: Self | None = None,
        height: float = 0,
        distance: float = 1000,
        workers: int = 4,
    ) -> pd.DataFrame:
        """Points in the sun at some times, on a surface model.

        Parameters
        ----------
        points : geopandas.GeoSeries or geopandas.GeoDataFrame
            Points, in any CRS.
        times : pandas.DatetimeIndex
            Times with a time zone.
        ground, height, workers
            As in ``horizon``.
        distance : float, default 1000
            Farthest obstacles. A building of 50 m hides a sun at 3 degrees from
            about 1 km.

        Returns
        -------
        pandas.DataFrame
            True in the sun and False in the shade or at night, with the index of the
            points and a column by time; empty for the points without altitude. The
            mean of a row is the part of the times in the sun.

        See Also
        --------
        sun_position : position of the sun used here, at the center of each group of
            neighbor points.
        """
        times = check_times(times)

        def compute(around: _Around) -> np.ndarray:
            return around.sun(times)

        values, known = self._around(
            points, ground, height, distance, workers, compute, len(times)
        )
        return pd.DataFrame(
            {
                time: pd.array(
                    pa.array(column, mask=~known), dtype=pd.ArrowDtype(pa.bool_())
                )
                for time, column in zip(times, values.T.astype(bool), strict=True)
            },
            index=points.index,
            columns=times,
        )

    def sky_view(
        self,
        points: gpd.GeoSeries | gpd.GeoDataFrame,
        ground: Self | None = None,
        height: float = 0,
        distance: float = 200,
        directions: int = 36,
        workers: int = 4,
    ) -> pd.Series:
        """Sky view factor of points, on a surface model.

        Part of the light of an even sky received by a horizontal ground: 1 in an open
        plain, 0 under a tree or a bridge. It is the mean of the squared cosine of the
        horizon angles.

        Parameters
        ----------
        points : geopandas.GeoSeries or geopandas.GeoDataFrame
            Points, in any CRS.
        ground, height, workers
            As in ``horizon``.
        distance : float, default 200
            Farthest obstacles.
        directions : int, default 36
            Number of directions, at even angles.

        Returns
        -------
        pandas.Series
            Values from 0 to 1, with the index of the points; empty for the points
            without altitude.
        """
        if directions != int(directions) or directions < 4:
            raise ValueError(f"directions is a number, at least 4, not {directions}")
        azimuths = np.arange(int(directions)) * 360 / int(directions)

        def compute(around: _Around) -> np.ndarray:
            angles = np.radians(np.maximum(np.nan_to_num(around.angles(azimuths)), 0))
            return np.square(np.cos(angles)).mean(axis=1, keepdims=True)

        values, _ = self._around(points, ground, height, distance, workers, compute, 1)
        return _table(values, ["sky_view"], points.index)["sky_view"]

    def _around(
        self, points, ground, height, distance, workers, compute, width
    ) -> tuple[np.ndarray, np.ndarray]:
        """Result of a function of the surface around each point, in ``width``
        columns, and points with an altitude. The points are computed by squares of
        the ground."""
        if len(self.bands) != 1:
            raise ValueError(f"a surface has a single band, not {self.bands}")
        if not self.crs.is_projected:
            raise ValueError("the distances need a projected CRS")
        if not (math.isfinite(distance) and distance > 0):
            raise ValueError(f"distance is a positive length, not {distance}")
        if not math.isfinite(height):
            raise ValueError(f"height is a length, not {height}")
        resolution = self.grid.resolution
        side = max(distance, 256 * resolution)
        if ((side + 2 * distance) / resolution) ** 2 > _MAX_SURFACE:
            raise ValueError(
                f"distance is too long for pixels of {resolution}: read a coarser "
                "surface, such as the images of read(factor=4)"
            )
        surface = self.sample(points).iloc[:, 0].to_numpy("float64", na_value=np.nan)
        base = surface
        if ground is not None:
            if len(ground.bands) != 1:
                raise ValueError(f"a ground has a single band, not {ground.bands}")
            base = ground.sample(points).iloc[:, 0]
            base = base.to_numpy("float64", na_value=np.nan)
        known = np.isfinite(base)
        covered = known & (surface - base > _terrain.COVER)
        geometry = points.geometry.to_crs(self.crs)
        x, y = geometry.x.to_numpy("float64"), geometry.y.to_numpy("float64")

        rows = np.flatnonzero(known)
        squares = pd.DataFrame({"x": x[rows] // side, "y": y[rows] // side})
        tasks = [
            (self, rows[part], x, y, base + height, covered, distance, compute)
            for part in squares.groupby(["x", "y"]).indices.values()
        ]
        results = _plan.run(_around_square, tasks, workers, None)
        values = np.full((len(points), width), np.nan)
        for part, result, _ in results:
            values[part] = result
        logger.info(
            "surface: %d points, %d without altitude, %d under a tree, a bridge or a "
            "roof, %d with a part of the surroundings out of the tiles",
            len(points),
            (~known).sum(),
            covered.sum(),
            sum(missing for *_, missing in results),
        )
        return values, known

    def _select(self, bands: list[str] | None) -> tuple[list[str], list[int]]:
        """Names and positions of bands."""
        if bands is None:
            bands = self.bands
        names = [bands] if isinstance(bands, str) else list(bands)
        unknown = [name for name in names if name not in self.bands]
        if unknown or not names:
            raise ValueError(f"no bands {unknown}, the bands are {self.bands}")
        return names, [self.bands.index(name) for name in names]


def _check_factor(factor: int) -> int:
    if factor != int(factor) or factor < 1:
        raise ValueError(f"factor is a number of pixels, not {factor}")
    return int(factor)


def _results_table(results: list[tuple], index: pd.Index) -> pd.DataFrame:
    """Table of the results of ``map``, from their position and piece."""
    rows = [
        (result if isinstance(result, dict) else {"value": result}) if called else {}
        for _, _, called, result in results
    ]
    names = list(dict.fromkeys(name for row in rows for name in row))
    columns = {"piece": _column([piece for _, piece, _, _ in results])}
    if "piece" in names:
        raise ValueError("the function cannot return a column named piece")
    columns |= {name: _column([row.get(name) for row in rows]) for name in names}
    positions = np.array([position for position, *_ in results], dtype="int64")
    return pd.DataFrame(columns, index=index.take(positions))


def _column(values: list) -> pd.api.extensions.ExtensionArray | np.ndarray:
    """Arrow array, or objects for the values which are not of an Arrow type."""
    try:
        array = pa.array(values, from_pandas=True)
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
        objects = np.empty(len(values), dtype=object)
        objects[:] = values
        return objects
    return pd.array(array, dtype=pd.ArrowDtype(array.type))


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


def _check_call(folder: Path, call: dict[str, Any]) -> None:
    """Keep the arguments of segment_to_folder, or compare them with those kept."""
    path = folder / "segment.json"
    if path.exists():
        # the folders of the versions without layout
        kept = {"layout": "grid"} | json.loads(path.read_text(encoding="utf-8"))
        other = [name for name in call if kept.get(name) != call[name]]
        if other:
            raise ValueError(
                f"{folder} has the tiles of another call ({', '.join(other)}): "
                "use another folder"
            )
        return
    if folder.is_dir() and any(folder.glob("class_*.tif")):
        raise ValueError(f"{folder} has tiles without {path.name}: use another folder")
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(call, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def _relative(path: str, folder: Path) -> str:
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:  # another drive, on Windows
        return Path(path).as_posix()


def _empty(band: np.ndarray, valid: np.ndarray) -> np.ndarray:
    return ~valid | np.isnan(band) if band.dtype.kind == "f" else ~valid


@dataclass(frozen=True, eq=False)
class _Around:
    """Surface around neighbor points."""

    surface: _terrain.Surface
    row: np.ndarray
    col: np.ndarray
    altitude: np.ndarray
    covered: np.ndarray
    distance: float
    resolution: float
    # position of the center on the earth, and direction of the north in the image
    center: tuple[float, float, float]

    def tangents(self, azimuth: float, distance: float) -> np.ndarray:
        """Tangent of the highest obstacle in a direction, in degrees from the north."""
        angle = math.radians(azimuth + self.center[2])
        far = min(distance, self.distance) / self.resolution
        result = np.empty(len(self.row), dtype="float32")
        for start in range(0, len(self.row), _terrain.CHUNK):
            part = slice(start, start + _terrain.CHUNK)
            result[part] = self.surface.tangents(
                self.row[part],
                self.col[part],
                self.altitude[part],
                angle,
                far,
                self.resolution,
            )
        result[self.covered] = np.inf
        return result

    def angles(self, azimuths: np.ndarray) -> np.ndarray:
        """Angles of the obstacles, in degrees; NaN where nothing is known."""
        result = np.empty((len(self.row), len(azimuths)))
        for i, azimuth in enumerate(azimuths.tolist()):
            tangents = self.tangents(azimuth, self.distance)
            result[:, i] = np.degrees(np.arctan(tangents))
            result[tangents == -np.inf, i] = np.nan
        return result

    def sun(self, times: pd.DatetimeIndex) -> np.ndarray:
        """1 in the sun, 0 in the shade."""
        longitude, latitude, _ = self.center
        sun = sun_position(times, longitude, latitude)
        result = np.zeros((len(self.row), len(times)))
        highest = float(self.surface.altitudes.max(initial=-np.inf))
        rise = max(highest - float(self.altitude.min()), 0)
        for i, (azimuth, elevation) in enumerate(sun.itertuples(index=False)):
            if elevation <= 0:
                continue
            tangent = math.tan(math.radians(elevation))
            # nothing is high enough to hide the sun from farther
            far = rise / tangent + self.resolution
            result[:, i] = self.tangents(azimuth, far) < tangent
        return result


def _around_square(task: tuple) -> tuple[np.ndarray, np.ndarray, int]:
    """Read the surface around some points: their rows, results, and the number of
    points near a place without data."""
    series, rows, x, y, altitude, covered, distance, compute = task
    x, y = x[rows], y[rows]
    bounds = (x.min(), y.min(), x.max(), y.max())
    image = series.read(bounds, margin=distance + series.grid.resolution)
    altitudes = np.where(image.valid, image.data[0], -np.inf).astype("float32")
    left, top = image.origin
    row = (top - y) / image.resolution
    col = (x - left) / image.resolution
    surface = _terrain.Surface(altitudes)
    missing = 0
    if not image.valid.all():
        # distance to the nearest pixel without data, on squares
        lost_row, lost_col = np.nonzero(_any_missing(image.valid))
        lost = shapely.STRtree(shapely.points(lost_col + 0.5, lost_row + 0.5))
        near = shapely.points(col / _LOST, row / _LOST)
        reach = distance / image.resolution / _LOST
        missing = len(np.unique(lost.query(near, "dwithin", distance=reach)[0]))
    around = _Around(
        surface,
        row.astype("float32"),
        col.astype("float32"),
        altitude[rows].astype("float32"),
        covered[rows],
        distance,
        image.resolution,
        north(series.crs, float(np.mean(bounds[::2])), float(np.mean(bounds[1::2]))),
    )
    return rows, compute(around), missing


# side of the squares used to find the places without data, in pixels
_LOST = 32


def _any_missing(valid: np.ndarray) -> np.ndarray:
    height, width = valid.shape
    lost = ~np.pad(valid, ((0, -height % _LOST), (0, -width % _LOST)), mode="edge")
    return lost.reshape(-(-height // _LOST), _LOST, -1, _LOST).any(axis=(1, 3))


def _table(values: np.ndarray, names: list, index: pd.Index) -> pd.DataFrame:
    """Table of floats, empty where they are NaN."""
    return pd.DataFrame(
        {
            name: pd.array(
                pa.array(column.astype("float32"), from_pandas=True),
                dtype=pd.ArrowDtype(pa.float32()),
            )
            for name, column in zip(names, values.T, strict=True)
        },
        index=index,
        columns=names,
    )
