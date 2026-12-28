"""Write GeoTIFF files, without GDAL."""

from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pyproj
import tifffile

# side of the internal tiles
_BLOCK = 256


def _geo_keys(crs: pyproj.CRS) -> list[int]:
    code = crs.to_epsg()
    if code is None or not (crs.is_projected or crs.is_geographic):
        raise ValueError(f"only a projected or geographic EPSG CRS, not {crs.name}")
    # GTModelType, GTRasterType (a pixel is an area), then the code of the CRS
    model, key = (1, 3072) if crs.is_projected else (2, 2048)
    keys = [(1024, 0, 1, model), (1025, 0, 1, 1), (key, 0, 1, code)]
    return [1, 1, 0, len(keys), *(value for entry in keys for value in entry)]


def write_tiff(
    path: Path,
    data: np.ndarray,
    crs: pyproj.CRS,
    origin: tuple[float, float],
    resolution: float,
    bands: list[str],
    nodata: float | None,
) -> None:
    """Write an image (bands, rows, columns) with internal tiles and names."""
    keys = _geo_keys(crs)
    item = '<Item name="DESCRIPTION" sample="{}" role="description">{}</Item>'
    names = "".join(item.format(i, escape(name)) for i, name in enumerate(bands))
    # code, type, number of values, values, only on the first image
    tags = [
        (33550, "d", 3, (resolution, resolution, 0.0), True),
        (33922, "d", 6, (0.0, 0.0, 0.0, *origin, 0.0), True),
        (34735, "H", len(keys), keys, True),
        (42112, "s", 0, f"<GDALMetadata>{names}</GDALMetadata>".encode(), True),
    ]
    if nodata is not None:
        tags.append((42113, "s", 0, repr(nodata), True))
    count = data.shape[0]
    colors = count == 3 and data.dtype == "uint8"
    options = {}
    if count > 1:
        options["planarconfig"] = "contig"
        if not colors:
            options["extrasamples"] = ["unspecified"] * (count - 1)
    tifffile.imwrite(
        path,
        np.moveaxis(data, 0, -1) if count > 1 else data[0],
        photometric="rgb" if colors else "minisblack",
        tile=(_BLOCK, _BLOCK),
        compression="zlib",
        # the predictor of floats needs another package
        predictor=2 if data.dtype.kind in "iu" else None,
        extratags=tags,
        metadata=None,
        **options,
    )
