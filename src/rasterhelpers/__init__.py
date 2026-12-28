"""Read a folder of aligned GeoTIFF tiles as one raster."""

import logging

from .grid import Grid
from .group import Group
from .logs import LOGGER, report
from .raster import Raster
from .series import RasterSeries

__all__ = ["Grid", "Group", "Raster", "RasterSeries", "report"]

# a library only adds a NullHandler: the application chooses where the log goes
logging.getLogger(LOGGER).addHandler(logging.NullHandler())
