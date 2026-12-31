"""Polygons of vector files written as tiles of codes, such as a land cover."""

import json
import logging
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyogrio
import pyproj
import shapely

from .grid import crs_name, polygon_area
from .raster import Raster
from .series import _NO_CLASS, RasterSeries

logger = logging.getLogger(__name__)

# side of the squares drawn one by one, in pixels, and number of points above which a
# polygon is cut in squares before: else it is drawn whole in each square it touches.
# The paved ground of a city is one polygon of a million points, or pieces of thousands
_SQUARE, _LARGE = 500, 1000
# the underscore hides it from the readers of a folder of data, as pyarrow
_CALL = "_rasterize.json"


def rasterize_to_folder(
    files: str | Path | Sequence[str | Path],
    folder: str | Path,
    column: str,
    area,
    resolution: float = 0.2,
    tile_size: int = 5000,
    layer: str | None = None,
    workers: int = 4,
) -> RasterSeries:
    """Codes of the polygons of vector files, written in a folder of tiles.

    To read many times a land cover published as polygons, such as CoSIA of the IGN,
    as any other series. A pixel gets the code of the polygon that holds its center,
    the last one if several do.

    A tile is written when it is complete, and is never made again: called with a
    larger area, or after an interruption, only the missing tiles are computed. Use a
    folder by edition of the files.

    Parameters
    ----------
    files : str, pathlib.Path or sequence of them
        Vector files read by GDAL, or GeoParquet files, all in the same projected CRS.
        A folder gives its GeoPackages, or its Parquet files if it has none. They may
        cover different places. A Parquet file needs the ``bbox`` column that geopandas
        writes with ``write_covering_bbox=True``: sorted by place, a single file of a
        whole department is read as fast as many small ones.
    folder : str or pathlib.Path
        Created if needed. It also gets ``_rasterize.json``: the arguments of the call
        and the files used.
    column : str
        Column of the codes: integers from 0 to 254.
    area : tuple, shapely polygon, GeoSeries or GeoDataFrame
        Where the tiles are needed. The tiles are whole, also outside of it.
    resolution : float, default 0.2
        Size of a pixel, in the unit of the CRS.
    tile_size : int, default 5000
        Side of the tiles, in pixels. The tiles are aligned on the multiples of their
        side.
    layer : str, optional
        Layer of the files, needed when they have several ones. Not for Parquet files.
    workers : int, default 4
        Tiles computed at the same time.

    Returns
    -------
    RasterSeries
        With a band ``class`` of type ``uint8``. 255 is the value without polygon.

    Raises
    ------
    ImportError
        Without rasterio, which is optional.
    ValueError
        If the folder has tiles of another call or of other files, if no file covers
        the area, or if a Parquet file is not a GeoParquet file with a ``bbox`` column.

    Examples
    --------
    >>> cover = rh.rasterize_to_folder(  # doctest: +SKIP
    ...     "cosia/2023-01-01", "cosia_20cm/2023-01-01", "numero", streets
    ... )
    """
    try:
        import rasterio.features  # noqa: F401
    except ImportError as error:
        raise ImportError("rasterize_to_folder needs rasterio") from error
    if tile_size != int(tile_size) or tile_size < 1:
        raise ValueError(f"tile_size is a number of pixels, not {tile_size}")
    if not resolution > 0:
        raise ValueError(f"resolution must be positive, not {resolution}")
    sources, crs = _sources(files, layer)
    polygon, bounds = polygon_area(area, crs)
    shape = shapely.box(*bounds) if polygon is None else polygon

    size, side = int(tile_size), int(tile_size) * resolution
    xmin, ymin, xmax, ymax = (v / side for v in bounds)
    cols, rows = np.meshgrid(
        np.arange(math.floor(xmin), math.ceil(xmax)),
        np.arange(math.floor(ymin), math.ceil(ymax)) + 1,
    )
    left, top = cols.ravel() * side, rows.ravel() * side
    boxes = shapely.box(left, top - side, left + side, top)
    shapely.prepare(shape)
    wanted = shapely.intersects(shape, boxes) & ~shapely.touches(shape, boxes)
    # the files with a part of each tile
    i, j = shapely.STRtree(sources["box"].to_numpy()).query(boxes[wanted])
    i = np.flatnonzero(wanted)[i]
    inside = shapely.area(shapely.intersection(boxes[i], sources["box"].iloc[j])) > 0
    found = pd.Series(sources.index[j[inside]]).groupby(i[inside]).agg(list)
    if not len(found):
        raise ValueError("no file covers the area")

    folder = Path(folder)
    call = {"column": column, "layer": layer, "resolution": float(resolution)}
    call |= {"tile_size": size, "crs": crs_name(crs)}
    paths = {n: folder / f"class_{left[n]:.10g}_{top[n]:.10g}.tif" for n in found.index}
    todo = [n for n, path in paths.items() if not path.exists()]
    done = found.drop(todo).explode().unique()
    _check_folder(folder, call, sources["size"].to_dict(), done)
    logger.info("rasterize_to_folder: %d tiles, %d to write", len(paths), len(todo))

    def write(n: int) -> bool:
        box = tuple(shapely.bounds(boxes[n]))
        parts = [_read(sources["path"][x], layer, column, box) for x in found[n]]
        parts = pd.concat([p for p in parts if len(p)] or parts[:1], ignore_index=True)
        codes = _draw(parts, column, (left[n], top[n]), resolution, size)
        valid = codes != _NO_CLASS
        if not valid.any():
            return False
        tile = Raster(
            np.where(valid, codes, 0)[None],
            valid,
            crs,
            (left[n], top[n]),
            resolution,
            ["class"],
        )
        # an interrupted tile keeps another name
        partial = paths[n].with_suffix(".part")
        tile.to_tiff(partial, nodata=_NO_CLASS)
        partial.replace(paths[n])
        logger.info("%s written", paths[n].name)
        return True

    with ThreadPoolExecutor(workers) as pool:
        written = list(pool.map(write, todo))
    if not any(written) and len(todo) == len(paths):
        raise ValueError("no polygon in the area")
    return RasterSeries.from_folder(folder, "class_*.tif", ["class"])


def _sources(files, layer: str | None) -> tuple[pd.DataFrame, pyproj.CRS]:
    """The files by name: path, size in bytes and box; and their CRS"""
    if isinstance(files, str | Path):
        path = Path(files)
        files = [path]
        if path.is_dir():
            files = sorted(path.glob("*.gpkg")) or sorted(path.glob("*.parquet"))
    files = [Path(x) for x in files]
    if not files:
        raise FileNotFoundError("no vector file")
    names = [x.name for x in files]
    if len(set(names)) < len(names):
        raise ValueError("two files have the same name")
    infos = [_describe(x, layer) for x in files]
    systems = {None if crs is None else crs_name(crs) for crs, _ in infos}
    if len(systems) > 1 or None in systems:
        raise ValueError("the files do not have the same CRS")
    crs = infos[0][0]
    if not crs.is_projected:
        raise ValueError(f"{crs.name} is not a projected CRS")
    boxes = [box for _, box in infos]
    sizes = [x.stat().st_size for x in files]
    table = pd.DataFrame({"path": files, "size": sizes, "box": boxes}, index=names)
    return table, crs


def _is_parquet(path: Path) -> bool:
    return path.suffix.lower() in (".parquet", ".geoparquet")


def _geo(path: Path) -> tuple[str, dict, int]:
    """Name of the geometry column of a GeoParquet file, what is said of it, and number
    of rows"""
    footer = pq.read_metadata(path)
    text = (footer.metadata or {}).get(b"geo")
    if text is None:
        raise ValueError(f"{path.name} is not a GeoParquet file")
    geo = json.loads(text)
    name = geo["primary_column"]
    return name, geo["columns"][name], footer.num_rows


def _describe(
    path: Path, layer: str | None
) -> tuple[pyproj.CRS | None, shapely.Polygon]:
    """CRS and box of a file"""
    if _is_parquet(path):
        if layer is not None:
            raise ValueError(f"{path.name} has no layers: leave out layer")
        _, geo, rows = _geo(path)
        if rows and ("covering" not in geo or "bbox" not in geo):
            raise ValueError(
                f"{path.name} has no bbox column: write it with "
                "to_parquet(write_covering_bbox=True) of geopandas"
            )
        # without the key, the standard says longitudes and latitudes
        crs, box = geo.get("crs", "OGC:CRS84"), np.array(geo.get("bbox", []), float)
        # with heights, there are six values
        box = np.r_[box[:2], box[len(box) // 2 :][:2]]
        filled = rows and np.isfinite(box).all()
    else:
        info = pyogrio.read_info(path, layer=layer, force_total_bounds=True)
        crs, box, filled = info["crs"], info["total_bounds"], info["features"]
    crs = None if crs is None else pyproj.CRS(crs)
    return crs, shapely.box(*box) if filled else shapely.Polygon()


def _read(
    path: Path, layer: str | None, column: str, box: tuple[float, float, float, float]
) -> gpd.GeoDataFrame:
    """The polygons of a file near a box, and their codes"""
    if not _is_parquet(path):
        options = {"layer": layer, "columns": [column], "bbox": box, "use_arrow": True}
        return pyogrio.read_dataframe(path, **options)
    name, _, _ = _geo(path)
    # not the columns of the folders year=2026
    options = {"columns": [column, name], "bbox": box, "partitioning": None}
    frame = gpd.read_parquet(path, **options)
    return frame if name == "geometry" else frame.rename_geometry("geometry")


def _check_folder(folder: Path, call: dict, sizes: dict, used: np.ndarray) -> None:
    """Keep the arguments and the files, or compare them with those kept: the tiles
    already there must be those of the same files"""
    path = folder / _CALL
    kept = {}
    if path.exists():
        kept = json.loads(path.read_text(encoding="utf-8"))
        other = [name for name in call if kept.get(name) != call[name]]
        if other:
            raise ValueError(
                f"{folder} has the tiles of another call ({', '.join(other)}): "
                "use another folder"
            )
    elif folder.is_dir() and any(folder.glob("class_*.tif")):
        raise ValueError(f"{folder} has tiles without {_CALL}: use another folder")
    before = kept.get("files", {})
    other = [name for name in used if before.get(name) != sizes[name]]
    if other:
        raise ValueError(
            f"{folder} has tiles made without {other[0]}, or before it changed: use "
            "another folder"
        )
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(call | {"files": before | sizes}, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def _cut(
    shapes: np.ndarray,
    left: float,
    bottom: float,
    right: float,
    top: float,
    margin: float,
) -> np.ndarray:
    """Parts of polygons in a box and a margin around it. Not with clip_by_rect: it
    sometimes fills the holes of large polygons (seen with GEOS 3.15.1)"""
    box = shapely.box(left - margin, bottom - margin, right + margin, top + margin)
    try:
        return shapely.intersection(shapes, box)
    except shapely.errors.GEOSException:
        # an invalid polygon. Not checked before: slow with a million points
        options = {"method": "structure", "keep_collapsed": False}
        return shapely.intersection(shapely.make_valid(shapes, **options), box)


def _draw(
    parts: gpd.GeoDataFrame,
    column: str,
    corner: tuple[float, float],
    resolution: float,
    size: int,
) -> np.ndarray:
    """Codes of the pixels of a tile from its top left corner"""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    codes = np.full((size, size), _NO_CLASS, dtype="uint8")
    shapes = parts.geometry.to_numpy()
    shapes, values = shapes[~shapely.is_missing(shapes)], parts[column]
    values = values[~shapely.is_missing(parts.geometry.to_numpy())]
    if not len(shapes):
        return codes
    if values.isna().any() or not values.between(0, _NO_CLASS - 1).all():
        raise ValueError(f"{column} must have integers from 0 to {_NO_CLASS - 1}")
    values = values.to_numpy("int64")
    large = shapely.get_num_coordinates(shapes) > _LARGE
    tree = shapely.STRtree(shapes)
    left, top = corner
    side, height = _SQUARE * resolution, size * resolution
    count = math.ceil(size / _SQUARE)
    for col in range(count):
        # a pixel of margin: the cuts are not on the squares
        x = left + col * side
        strip = shapes.copy()
        strip[large] = _cut(shapes[large], x, top - height, x + side, top, resolution)
        for row in range(count):
            y = top - row * side
            near = np.sort(tree.query(shapely.box(x, y - side, x + side, y)))
            pieces = strip[near]
            cut = large[near]
            pieces[cut] = _cut(pieces[cut], x, y - side, x + side, y, resolution)
            some = ~shapely.is_empty(pieces)
            if not some.any():
                continue
            place = (
                slice(row * _SQUARE, min((row + 1) * _SQUARE, size)),
                slice(col * _SQUARE, min((col + 1) * _SQUARE, size)),
            )
            codes[place] = rasterize(
                zip(pieces[some], values[near][some], strict=True),
                codes[place].shape,
                fill=_NO_CLASS,
                transform=from_origin(x, y, resolution, resolution),
                dtype="uint8",
            )
    return codes
