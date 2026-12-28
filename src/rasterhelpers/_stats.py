"""Statistics of pixels, for an image or by part."""

from collections.abc import Callable, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely

FUNCTIONS: dict[str, Callable[[np.ndarray], float]] = {
    "count": len,
    "sum": np.sum,
    "mean": np.mean,
    "std": np.std,
    "min": np.min,
    "median": np.median,
    "max": np.max,
}
DEFAULT = ("count", "mean", "std", "min", "median", "max")


def check_functions(functions: Sequence[str]) -> list[str]:
    functions = [functions] if isinstance(functions, str) else list(functions)
    unknown = [name for name in functions if name not in FUNCTIONS]
    if unknown or not functions:
        raise ValueError(f"no functions {unknown}, among {list(FUNCTIONS)}")
    return functions


def check_polygons(polygons, crs: pyproj.CRS) -> np.ndarray:
    """Array of polygons in ``crs``, None for the missing and empty ones."""
    if not isinstance(polygons, gpd.GeoDataFrame | gpd.GeoSeries):
        raise TypeError("polygons must be a GeoSeries or a GeoDataFrame")
    shapes = polygons.geometry
    if shapes.crs is None:
        raise ValueError("the polygons have no CRS, set it with set_crs")
    shapes = shapes.to_crs(crs).to_numpy()
    # -1: missing geometry
    kinds = [shapely.GeometryType.POLYGON, shapely.GeometryType.MULTIPOLYGON, -1]
    if not np.isin(shapely.get_type_id(shapes), kinds).all():
        raise ValueError("all the geometries must be polygons")
    return np.where(shapely.is_empty(shapes), None, shapes)


def values(pixels: np.ndarray) -> np.ndarray:
    """Values of a band without NaN; float32 are not precise enough for sums."""
    if pixels.dtype.kind != "f":
        return pixels
    return pixels[~np.isnan(pixels)].astype("float64", copy=False)


def compute(pixels: np.ndarray, functions: list[str]) -> list[float | None]:
    """Statistics of the pixels of a band, None without values."""
    pixels = values(pixels)
    if not len(pixels):
        return [0 if name == "count" else None for name in functions]
    return [
        len(pixels) if name == "count" else FUNCTIONS[name](pixels).item()
        for name in functions
    ]


def table(rows: list[list], names: list[str], index: pd.Index) -> pd.DataFrame:
    """DataFrame of Arrow types from rows of statistics."""
    columns = zip(*rows, strict=True) if rows else [[] for _ in names]
    return pd.DataFrame(
        {
            name: pd.array(
                list(column),
                dtype="int64[pyarrow]"
                if name.endswith("count")
                else "float64[pyarrow]",
            )
            for name, column in zip(names, columns, strict=True)
        },
        index=index,
    )


def names(bands: list[str], functions: list[str]) -> list[str]:
    return [f"{band}_{name}" for band in bands for name in functions]


class Parts:
    """Statistics of a band of a polygon, read part by part.

    Only the median needs to keep the pixels.
    """

    def __init__(self, functions: list[str]) -> None:
        self.functions = functions
        self.count = 0
        self.sum = 0
        self.mean = 0.0
        self.squares = 0.0
        self.min = None
        self.max = None
        self.kept: list[np.ndarray] | None = [] if "median" in functions else None

    def __len__(self) -> int:
        return self.count

    def __repr__(self) -> str:
        return f"Parts({self.functions}, count={self.count})"

    def add(self, pixels: np.ndarray) -> None:
        pixels = values(pixels)
        count = len(pixels)
        if not count:
            return
        total = pixels.sum().item()
        mean = total / count
        # squares of the distances to the mean of the two sets together (Chan et
        # al.): precise even when the values are far from 0
        delta = mean - self.mean
        both = self.count + count
        if "std" in self.functions:
            self.squares += pixels.var().item() * count
            self.squares += delta**2 * self.count * count / both
        self.sum += total
        self.count = both
        self.mean = self.sum / both
        if "min" in self.functions:
            low = pixels.min().item()
            self.min = low if self.min is None else min(self.min, low)
        if "max" in self.functions:
            high = pixels.max().item()
            self.max = high if self.max is None else max(self.max, high)
        if self.kept is not None:
            self.kept.append(pixels)

    def results(self) -> list[float | None]:
        if not self.count:
            return [0 if name == "count" else None for name in self.functions]
        found = {
            "count": self.count,
            "sum": self.sum,
            "mean": self.mean,
            "std": (self.squares / self.count) ** 0.5,
            "min": self.min,
            "max": self.max,
        }
        if self.kept is not None:
            found["median"] = np.median(np.concatenate(self.kept)).item()
        return [found[name] for name in self.functions]
