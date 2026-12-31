"""Read a folder of aligned GeoTIFF tiles as one raster."""

import logging

from ._vector import rasterize_to_folder
from .grid import Grid
from .group import Group
from .logs import LOGGER, report
from .model import Model
from .raster import Raster
from .series import RasterSeries
from .sun import sun_position

__all__ = [
    "Grid",
    "Group",
    "Model",
    "Raster",
    "RasterSeries",
    "rasterize_to_folder",
    "report",
    "sun_position",
]

# a library only adds a NullHandler: the application chooses where the log goes
logging.getLogger(LOGGER).addHandler(logging.NullHandler())
