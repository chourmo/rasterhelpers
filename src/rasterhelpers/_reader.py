"""Read the blocks of GeoTIFF files: the only module which knows the file format.

async-geotiff is asynchronous. Its calls run in an event loop kept in a thread,
so that the functions of this module are normal functions, also in a notebook
where another loop is already running.
"""

import asyncio
import io
import os
import threading
from collections.abc import Coroutine, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyproj
from async_geotiff import GeoTIFF
from obstore.store import LocalStore
from PIL import Image

from ._pixels import reduce

# files opened at the same time
_MAX_OPENING = 32
# headers kept in memory: about 100 kB for a file of 6000 blocks
_MAX_CACHED = 512
# size of the decoded blocks kept in memory at the same time
_BATCH_BYTES = 128_000_000
# values of the TIFF format
_JPEG, _GRAY, _YCBCR = 7, 1, 6
# averages that the JPEG format gives without decoding all the pixels
_JPEG_FACTORS = (2, 4, 8)
# blocks decoded by a turn of a thread
_TURN = 16

_loop: asyncio.AbstractEventLoop | None = None
_loop_pid: int | None = None
_lock = threading.Lock()


def _run[T](coroutine: Coroutine[None, None, T]) -> T:
    """Result of a coroutine, run in the thread of the package."""
    global _loop, _loop_pid
    with _lock:
        # a forked process does not get the thread of its parent
        if _loop is None or _loop_pid != os.getpid():
            _loop = asyncio.new_event_loop()
            _loop_pid = os.getpid()
            threading.Thread(
                target=_loop.run_forever, name="rasterhelpers", daemon=True
            ).start()
    future = asyncio.run_coroutine_threadsafe(coroutine, _loop)
    try:
        return future.result()
    except BaseException:
        future.cancel()
        raise


@dataclass(frozen=True, eq=False)
class TiffFile:
    """An open GeoTIFF: its description, and where its blocks are."""

    path: str
    crs: pyproj.CRS
    origin: tuple[float, float]
    resolution: float
    width: int
    height: int
    count: int
    dtype: np.dtype
    nodata: float | None
    block_width: int
    block_height: int
    # if each block has data, by row and column
    stored: np.ndarray
    geotiff: GeoTIFF

    @property
    def block_bytes(self) -> int:
        """Size of a decoded block and of its mask."""
        pixels = self.block_width * self.block_height
        return pixels * (self.count * self.dtype.itemsize + 1)

    def reducible(self, factor: int) -> bool:
        """If the blocks can be decoded at a resolution ``factor`` times lower: JPEG
        images of 8 bits, whose blocks and size are multiples of the factor."""
        ifd = self.geotiff.ifd
        kind = (self.count, ifd.photometric_interpretation)
        sizes = (self.width, self.height, self.block_width, self.block_height)
        return (
            factor in _JPEG_FACTORS
            and ifd.compression == _JPEG
            and kind in ((1, _GRAY), (3, _YCBCR))
            and self.dtype == np.uint8
            and self.nodata is None
            and not any(size % factor for size in sizes)
        )


def _describe(path: str, geotiff: GeoTIFF) -> TiffFile:
    ifd = geotiff.ifd
    if ifd.tile_byte_counts is None:
        raise ValueError(
            "the file has no internal tiles, convert it, for instance with "
            "gdal_translate -co TILED=YES -co COMPRESS=ZSTD"
        )
    if geotiff.dtype is None:
        raise ValueError("the type of the pixels is not supported")
    a, b, x, d, e, y = tuple(geotiff.transform)[:6]
    if b != 0 or d != 0 or a <= 0 or not np.isclose(a, -e, rtol=1e-9, atol=0):
        raise ValueError("the pixels are not squares aligned with the axes")

    columns, rows = geotiff.tile_count
    # one image of blocks by band when the bands are stored apart
    counts = np.array(ifd.tile_byte_counts).reshape(-1, rows, columns)
    stored = (counts > 0).all(axis=0)
    if geotiff.mask_ifd is not None:
        mask_counts = np.array(geotiff.mask_ifd.tile_byte_counts)
        stored &= mask_counts.reshape(rows, columns) > 0
    return TiffFile(
        path=path,
        crs=geotiff.crs,
        origin=(x, y),
        resolution=a,
        width=geotiff.width,
        height=geotiff.height,
        count=geotiff.count,
        dtype=geotiff.dtype,
        nodata=geotiff.nodata,
        block_width=geotiff.tile_width,
        block_height=geotiff.tile_height,
        stored=stored,
        geotiff=geotiff,
    )


@lru_cache(maxsize=64)
def _store(folder: str) -> LocalStore:
    return LocalStore(folder)


# open files, by path, size and date: a file which has changed is opened again
_cache: dict[tuple[str, int, int], TiffFile] = {}


async def _open(path: str, limit: asyncio.Semaphore) -> TiffFile:
    status = os.stat(path)
    key = (path, status.st_size, status.st_mtime_ns)
    if key in _cache:
        return _cache[key]
    folder, name = os.path.split(path)
    try:
        async with limit:
            geotiff = await GeoTIFF.open(name, store=_store(folder))
        file = _describe(path, geotiff)
    except Exception as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    while len(_cache) >= _MAX_CACHED:
        _cache.pop(next(iter(_cache)))
    _cache[key] = file
    return file


def open_files(paths: Sequence[str | Path]) -> list[TiffFile]:
    """Open files and read their headers."""

    async def open_all() -> list[TiffFile]:
        limit = asyncio.Semaphore(_MAX_OPENING)
        return await asyncio.gather(
            *[_open(os.path.abspath(path), limit) for path in paths]
        )

    return _run(open_all())


async def _fetch(file: TiffFile, xy: list[tuple[int, int]]) -> list:
    try:
        return await file.geotiff.fetch_tiles(xy)
    except Exception as error:
        raise ValueError(f"cannot read {file.path}: {error}") from error


def decoded_factor(files: dict[int, TiffFile], factor: int) -> int:
    """Average made while decoding the blocks: ``factor`` if all the files allow it,
    else 1."""
    return factor if all(file.reducible(factor) for file in files.values()) else 1


def _decode_reduced(
    tiles: list, tables: bytes | None, factor: int, gray: bool
) -> list[np.ndarray]:
    """Pixels (bands, rows, columns) of JPEG blocks, averaged while decoding."""
    # the tables are shared by the blocks: put back after the first marker
    start = b"" if tables is None else bytes(tables)[:-2]
    blocks = []
    for tile in tiles:
        content = bytes(tile.compressed_bytes)
        content = start + content[2:] if start else content
        with Image.open(io.BytesIO(content)) as image:
            width, height = image.width // factor, image.height // factor
            image.draft("L" if gray else "RGB", (width, height))
            pixels = np.asarray(image)
        if pixels.shape[:2] != (height, width):
            raise ValueError(f"a block cannot be decoded with the factor {factor}")
        blocks.append(np.atleast_3d(pixels).transpose(2, 0, 1))
    return blocks


async def _fetch_reduced(
    file: TiffFile, xy: list[tuple[int, int]], factor: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pixels and mask of JPEG blocks, averaged by squares of ``factor`` pixels.

    The blocks which have pixels without data are decoded, then averaged without
    these pixels."""
    geotiff = file.geotiff
    try:
        whole = [True] * len(xy)
        if geotiff.mask_ifd is not None:
            masks = await geotiff.mask_ifd.fetch_tiles(xy)
            masks = await asyncio.gather(*[mask.decode() for mask in masks])
            whole = [bool(np.asarray(mask).all()) for mask in masks]
        kept = [i for i, x in enumerate(whole) if x]
        others = [i for i, x in enumerate(whole) if not x]
        tiles, parts = await asyncio.gather(
            geotiff.ifd.fetch_tiles([xy[i] for i in kept]),
            geotiff.fetch_tiles([xy[i] for i in others]),
        )
        turns = [tiles[i : i + _TURN] for i in range(0, len(tiles), _TURN)]
        tables, gray = geotiff.ifd.jpeg_tables, file.count == 1
        turns = await asyncio.gather(
            *[
                asyncio.to_thread(_decode_reduced, turn, tables, factor, gray)
                for turn in turns
            ]
        )
    except Exception as error:
        raise ValueError(f"cannot read {file.path}: {error}") from error
    shape = file.block_height // factor, file.block_width // factor
    res: list = [None] * len(xy)
    for i, pixels in zip(kept, (x for turn in turns for x in turn), strict=True):
        res[i] = pixels, np.ones(shape, dtype=bool)
    for i, tile in zip(others, parts, strict=True):
        res[i] = reduce(tile.array.data, tile.array.mask, factor, 0)
    return res


def read_blocks(
    files: Sequence[TiffFile],
    file: np.ndarray,
    block_x: np.ndarray,
    block_y: np.ndarray,
    factor: int = 1,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Read blocks, a part at a time so that the memory is bounded.

    Parameters
    ----------
    files : sequence of TiffFile
        The open files.
    file, block_x, block_y : numpy.ndarray of int
        Position in ``files``, column and row of each block. The reading is
        faster when they are sorted by file, row and column.
    factor : int, default 1
        Average squares of ``factor`` pixels, if all the files are ``reducible``.

    Yields
    ------
    int, numpy.ndarray, numpy.ndarray
        Position of the block, its pixels (bands, rows, columns) and if they
        have data (rows, columns). The blocks without data are left out.
    """
    if not len(file):
        return
    size = np.array([f.block_bytes for f in files])[file].cumsum()
    parts = np.flatnonzero(np.diff(size // _BATCH_BYTES)) + 1
    for part in np.split(np.arange(len(file)), parts):
        # positions of the blocks of each file
        requests: dict[int, list[int]] = {}
        for i in part.tolist():
            if files[file[i]].stored[block_y[i], block_x[i]]:
                requests.setdefault(int(file[i]), []).append(i)

        async def fetch(requests=requests) -> list:
            calls = []
            for f, ids in requests.items():
                xy = [(int(block_x[i]), int(block_y[i])) for i in ids]
                if factor > 1:
                    calls.append(_fetch_reduced(files[f], xy, factor))
                else:
                    calls.append(_fetch(files[f], xy))
            return await asyncio.gather(*calls)

        blocks = _run(fetch())
        for (f, ids), tiles in zip(requests.items(), blocks, strict=True):
            for i, tile in zip(ids, tiles, strict=True):
                if factor > 1:
                    yield i, *tile
                    continue
                valid = _with_data(tile.array.data, files[f].nodata)
                if tile.array.mask is not None:
                    valid &= tile.array.mask
                yield i, tile.array.data, valid


def as_dtype(nodata: float | None, dtype: np.dtype) -> np.generic | None:
    """The nodata value in the type of the pixels, None if no pixel can have it."""
    if nodata is None:
        return None
    if dtype.kind == "f":
        # the nodata of a float32 file is written with more digits
        with np.errstate(over="ignore"):
            return dtype.type(nodata)
    limits = np.iinfo(dtype)
    if float(nodata).is_integer() and limits.min <= nodata <= limits.max:
        return dtype.type(int(nodata))
    return None


def _with_data(data: np.ndarray, nodata: float | None) -> np.ndarray:
    """If each pixel has data: at least one band with a value."""
    nodata = as_dtype(nodata, data.dtype)
    valid = np.ones(data.shape[1:], dtype=bool)
    if data.dtype.kind == "f":
        empty = np.isnan(data)
        if nodata is not None:
            empty |= data == nodata
        valid = ~empty.all(axis=0)
    elif nodata is not None:
        valid = (data != nodata).any(axis=0)
    return valid
