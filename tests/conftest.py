import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import rasterhelpers as rh

CRS = "EPSG:2154"
ORIGIN = (890000.0, 6250000.0)
RESOLUTION = 0.5
SIZE = 200


def write(path, data, left, top, resolution=RESOLUTION, crs=CRS, mask=None, **options):
    """Write a GeoTIFF, with internal blocks of 64 pixels by default."""
    options = {"tiled": True, "blockxsize": 64, "blockysize": 64} | options
    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),
        rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=data.shape[0],
            height=data.shape[1],
            width=data.shape[2],
            dtype=data.dtype,
            crs=crs,
            transform=from_origin(left, top, resolution, resolution),
            **options,
        ) as file,
    ):
        file.write(data)
        if mask is not None:
            file.write_mask(mask)
    return path


def write_tiles(folder, image, missing=(), masks=None, **options):
    """Cut an image (bands, rows, columns) in tiles of 200 pixels."""
    folder.mkdir(exist_ok=True)
    side = SIZE * RESOLUTION
    for y in range(image.shape[1] // SIZE):
        for x in range(image.shape[2] // SIZE):
            if (x, y) in missing:
                continue
            part = (
                slice(None),
                slice(y * SIZE, (y + 1) * SIZE),
                slice(x * SIZE, (x + 1) * SIZE),
            )
            write(
                folder / f"tile_{x}_{y}.tif",
                image[part],
                ORIGIN[0] + x * side,
                ORIGIN[1] - y * side,
                mask=None if masks is None else masks[part[1:]],
                **options,
            )
    return folder


@pytest.fixture(scope="session")
def image():
    """Three bands of 400 rows and 600 columns, all the pixels different."""
    return np.random.default_rng(0).integers(1, 65535, (3, 400, 600), dtype="uint16")


@pytest.fixture(scope="session")
def folder(tmp_path_factory, image):
    """3 x 2 tiles, without the tile (2, 1)."""
    path = tmp_path_factory.mktemp("rasters") / "tiles"
    return write_tiles(path, image, missing={(2, 1)}, compress="deflate")


@pytest.fixture
def series(folder):
    return rh.RasterSeries.from_folder(folder, bands=["red", "green", "blue"])
