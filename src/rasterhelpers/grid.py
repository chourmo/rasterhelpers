import math
from dataclasses import dataclass
from numbers import Real

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely

# a coordinate closer than this to the edge of a pixel, in pixels, is on the
# edge: 0.15 / 0.05 is 2.9999999999999996 in floating point
_SNAP = 1e-6

Bounds = tuple[float, float, float, float]


def crs_name(crs: pyproj.CRS) -> str:
    """Short name of a CRS: its code (``EPSG:2154``), else its name."""
    authority = crs.to_authority()
    return ":".join(authority) if authority else crs.name


def pixel_floor(values: np.ndarray) -> np.ndarray:
    """Floor of positions in pixels, exact on the edges of the pixels."""
    nearest = np.rint(values)
    return np.where(np.abs(values - nearest) < _SNAP, nearest, np.floor(values))


def area_geometry(area, crs: pyproj.CRS) -> tuple[shapely.Geometry | None, Bounds]:
    """Geometry (None for bounds) and bounds of an area, in ``crs``."""
    if isinstance(area, gpd.GeoDataFrame | gpd.GeoSeries):
        series = area.geometry
        if series.crs is None:
            raise ValueError("the area has no CRS, set it with set_crs")
        geometry = series.to_crs(crs).union_all()
    elif isinstance(area, shapely.Geometry):
        geometry = area
    else:
        bounds = tuple(float(value) for value in area)
        if len(bounds) != 4:
            raise ValueError("bounds are (xmin, ymin, xmax, ymax)")
        geometry = None
    if geometry is not None:
        if geometry.is_empty:
            raise ValueError("the area is empty")
        bounds = geometry.bounds
    if not all(map(math.isfinite, bounds)):
        raise ValueError(f"the bounds of the area are not finite: {bounds}")
    if bounds[0] > bounds[2] or bounds[1] > bounds[3]:
        raise ValueError(f"bounds are (xmin, ymin, xmax, ymax), not {bounds}")
    return geometry, bounds


def polygon_area(area, crs: pyproj.CRS) -> tuple[shapely.Geometry | None, Bounds]:
    """The same as area_geometry, for polygons or bounds only."""
    polygon, bounds = area_geometry(area, crs)
    if polygon is not None and polygon.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError(f"the area is not a polygon, but a {polygon.geom_type}")
    return polygon, bounds


def buffered_area(
    area, crs: pyproj.CRS, buffer: float
) -> tuple[shapely.Geometry | None, Bounds]:
    """The same as polygon_area, with a distance added around the area."""
    buffer = check_margin(buffer, "buffer")
    if not buffer:
        return polygon_area(area, crs)
    geometry, bounds = area_geometry(area, crs)
    if geometry is None:
        xmin, ymin, xmax, ymax = bounds
        return None, (xmin - buffer, ymin - buffer, xmax + buffer, ymax + buffer)
    return polygon_area(shapely.buffer(geometry, buffer), crs)


def check_margin(margin: float, name: str = "margin") -> float:
    if not (math.isfinite(margin) and margin >= 0):
        raise ValueError(f"{name} must be positive or zero, not {margin}")
    return float(margin)


@dataclass(frozen=True, repr=False)
class Grid:
    """Regular grid of square tiles, all with the same number of pixels.

    Only computes: no file is read. The tiles are numbered from the top left
    corner, ``tile_x`` to the east and ``tile_y`` to the south, like the pixels
    of a tile (``col`` and ``row``). The numbers may be negative.

    Two grids are equal when all their attributes are, and a grid can be the key
    of a dict.

    Parameters
    ----------
    crs : pyproj.CRS or anything it accepts
        Coordinate reference system.
    origin : tuple of float
        ``(x, y)`` of the top left corner of the tile ``(0, 0)``.
    resolution : float
        Size of a pixel, in the unit of the CRS.
    tile_size : int
        Number of pixels of the side of a tile.

    Examples
    --------
    >>> grid = Grid("EPSG:2154", (890000, 6250000), 0.5, 2000)
    >>> grid
    Grid('EPSG:2154', origin=(890000.0, 6250000.0), resolution=0.5, tile_size=2000)
    >>> grid.tiles((890900, 6249500, 891100, 6249600))
       tile_x  tile_y
    0       0       0
    1       1       0
    """

    crs: pyproj.CRS
    origin: tuple[float, float]
    resolution: float
    tile_size: int

    def __post_init__(self) -> None:
        x, y = self.origin
        origin = (float(x), float(y))
        if not all(map(math.isfinite, origin)):
            raise ValueError(f"origin must be finite, not {origin}")
        if not (
            isinstance(self.resolution, Real)
            and math.isfinite(self.resolution)
            and self.resolution > 0
        ):
            raise ValueError(f"resolution must be positive, not {self.resolution}")
        if self.tile_size != int(self.tile_size) or self.tile_size < 1:
            raise ValueError(f"tile_size is a number of pixels, not {self.tile_size}")
        # the dataclass is frozen
        object.__setattr__(self, "crs", pyproj.CRS.from_user_input(self.crs))
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "resolution", float(self.resolution))
        object.__setattr__(self, "tile_size", int(self.tile_size))

    def __repr__(self) -> str:
        return (
            f"Grid({crs_name(self.crs)!r}, origin={self.origin}, "
            f"resolution={self.resolution}, tile_size={self.tile_size})"
        )

    def locate(self, points: gpd.GeoSeries | gpd.GeoDataFrame) -> pd.DataFrame:
        """Tile and pixel of each point.

        Parameters
        ----------
        points : geopandas.GeoSeries or geopandas.GeoDataFrame
            Points, in any CRS.

        Returns
        -------
        pandas.DataFrame
            Columns ``tile_x``, ``tile_y``, ``row`` and ``col``, with the index
            of the points; empty for a missing point.
        """
        *columns, known = self._locate(points)
        names = ["tile_x", "tile_y", "row", "col"]
        return pd.DataFrame(
            {
                name: pd.Series(values, index=points.index)
                .astype("int64[pyarrow]")
                .where(known)
                for name, values in zip(names, columns, strict=True)
            },
            index=points.index,
        )

    def tiles(self, geometry, margin: float = 0) -> pd.DataFrame:
        """Tiles which cover a geometry.

        Parameters
        ----------
        geometry : shapely geometry, tuple, GeoSeries or GeoDataFrame
            A geometry or bounds ``(xmin, ymin, xmax, ymax)`` in the CRS of the
            grid, or geometries in any CRS.
        margin : float, default 0
            Distance around the geometry, in the unit of the CRS.

        Returns
        -------
        pandas.DataFrame
            Columns ``tile_x`` and ``tile_y``, sorted from the top left.
        """
        margin = check_margin(margin)
        shape, bounds = area_geometry(geometry, self.crs)
        row, col, height, width = self._window(bounds, margin)
        size = self.tile_size
        tile_y, tile_x = np.meshgrid(
            np.arange(row // size, (row + height - 1) // size + 1),
            np.arange(col // size, (col + width - 1) // size + 1),
            indexing="ij",
        )
        tile_x, tile_y = tile_x.ravel(), tile_y.ravel()
        if shape is not None and len(tile_x) > 1:
            shapely.prepare(shape)
            boxes = self._boxes(tile_x, tile_y)
            near = shapely.dwithin(shape, boxes, margin)
            tile_x, tile_y = tile_x[near], tile_y[near]
        return pd.DataFrame({"tile_x": tile_x, "tile_y": tile_y}).astype(
            "int64[pyarrow]"
        )

    # --- arrays, for the package ----------------------------------------

    def _coordinates(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Coordinates of the points in the CRS of the grid, NaN without any"""
        if not isinstance(points, gpd.GeoDataFrame | gpd.GeoSeries):
            if isinstance(points, pd.DataFrame) and {"x", "y"} <= set(points):
                return tuple(points[c].to_numpy(float, na_value=np.nan) for c in "xy")
            raise TypeError(
                "points must be a GeoSeries, a GeoDataFrame or a DataFrame with the "
                "columns x and y"
            )
        points = points.geometry
        if points.crs is None:
            raise ValueError("the points have no CRS, set it with set_crs")
        kinds = shapely.get_type_id(points.array)
        # -1: missing geometry
        if not np.isin(kinds, [shapely.GeometryType.POINT, -1]).all():
            raise ValueError("all the geometries must be points")
        # to_crs also computes between two descriptions of the same CRS
        if points.crs != self.crs:
            points = points.to_crs(self.crs)
        # an empty point has no coordinates
        xy, position = shapely.get_coordinates(points.array, return_index=True)
        x, y = np.full((2, len(points)), np.nan)
        x[position], y[position] = xy.T
        return x, y

    def _locate(self, points) -> tuple[np.ndarray, ...]:
        """tile_x, tile_y, row, col, and if each point is known (the others get
        zeros)."""
        x, y = self._coordinates(points)
        known = np.isfinite(x) & np.isfinite(y)
        col = pixel_floor((np.where(known, x, 0) - self.origin[0]) / self.resolution)
        row = pixel_floor((self.origin[1] - np.where(known, y, 0)) / self.resolution)
        col = np.where(known, col, 0).astype("int64")
        row = np.where(known, row, 0).astype("int64")
        size = self.tile_size
        return col // size, row // size, row % size, col % size, known

    def _window(
        self, bounds: Bounds, margin: float = 0, multiple: int = 1
    ) -> tuple[int, int, int, int]:
        """First row, first column, height and width of the pixels which cover
        bounds, from the origin of the grid, widened to a multiple."""
        xmin, ymin, xmax, ymax = bounds
        step = self.resolution * multiple
        left = (xmin - margin - self.origin[0]) / step
        right = (xmax + margin - self.origin[0]) / step
        top = (self.origin[1] - ymax - margin) / step
        bottom = (self.origin[1] - ymin + margin) / step
        col, row, minus_right, minus_bottom = (
            int(value) for value in pixel_floor(np.array([left, top, -right, -bottom]))
        )
        # a point or a line on an edge still covers one pixel
        width = max(-minus_right - col, 1)
        height = max(-minus_bottom - row, 1)
        return row * multiple, col * multiple, height * multiple, width * multiple

    def _boxes(self, tile_x: np.ndarray, tile_y: np.ndarray) -> np.ndarray:
        """Polygons of tiles."""
        side = self.resolution * self.tile_size
        left, top = self.origin[0] + tile_x * side, self.origin[1] - tile_y * side
        return shapely.box(left, top - side, left + side, top)
