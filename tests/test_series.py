import asyncio
import os
import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from conftest import ORIGIN, RESOLUTION, SIZE, write, write_tiles

import rasterhelpers as rh
from rasterhelpers import _reader

X, Y = ORIGIN
SIDE = SIZE * RESOLUTION


def centers(rows, cols, **kwargs):
    """Centers of pixels, from the top left of the first tile."""
    x = X + (np.asarray(cols) + 0.5) * RESOLUTION
    y = Y - (np.asarray(rows) + 0.5) * RESOLUTION
    return gpd.GeoSeries(gpd.points_from_xy(x, y), crs="EPSG:2154", **kwargs)


def bounds(row, col, height, width):
    return (
        X + col * RESOLUTION,
        Y - (row + height) * RESOLUTION,
        X + (col + width) * RESOLUTION,
        Y - row * RESOLUTION,
    )


# --- index --------------------------------------------------------------


def test_from_folder(series, folder):
    assert len(series) == 5
    assert series.grid == rh.Grid("EPSG:2154", ORIGIN, RESOLUTION, SIZE)
    assert (series.dtype, series.nodata) == ("uint16", None)
    pairs = zip(series.tiles["tile_x"], series.tiles["tile_y"], strict=True)
    assert list(pairs) == [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)]
    # the path and the geometry are those of the tile
    for x, y, path, geometry in series.tiles.itertuples(index=False, name=None):
        assert path == str(folder / f"tile_{x}_{y}.tif")
        with rasterio.open(path) as file:
            assert geometry.bounds == tuple(file.bounds)
    assert series.bounds == (X, Y - 2 * SIDE, X + 3 * SIDE, Y)
    assert series.crs == "EPSG:2154"
    assert "5 tiles" in repr(series) and "EPSG:2154" in repr(series)


def test_from_folder_pattern_and_default_names(folder):
    series = rh.RasterSeries.from_folder(folder, pattern="tile_0_*.tif")
    assert len(series) == 2
    assert series.bands == ["band_1", "band_2", "band_3"]


def test_from_folder_errors(tmp_path, folder):
    with pytest.raises(NotADirectoryError):
        rh.RasterSeries.from_folder(tmp_path / "none")
    with pytest.raises(FileNotFoundError):
        rh.RasterSeries.from_folder(tmp_path)
    with pytest.raises(ValueError, match="2 names for 3 bands"):
        rh.RasterSeries.from_folder(folder, bands=["a", "b"])
    with pytest.raises(ValueError, match="different names"):
        rh.RasterSeries.from_folder(folder, bands=["a", "a", "b"])


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"resolution": 0.25}, "resolution"),
        ({"crs": "EPSG:3944"}, "projection"),
        ({"nodata": 0}, "nodata"),
        ({"data": np.ones((3, 200, 200), "uint8")}, "type of pixels"),
        ({"data": np.ones((1, 200, 200), "uint16")}, "number of bands"),
        ({"data": np.ones((3, 200, 100), "uint16")}, "size"),
        ({"left": X + 3 * SIDE + 0.25}, "not aligned"),
        ({"left": X}, "several files"),
    ],
)
def test_one_file_is_different(tmp_path, folder, changes, message):
    copy = shutil.copytree(folder, tmp_path / "tiles")
    options = {
        "data": np.ones((3, 200, 200), "uint16"),
        "left": X + 3 * SIDE,
        "top": Y,
    }
    write(copy / "other.tif", **(options | changes))
    with pytest.raises(ValueError, match=message) as error:
        rh.RasterSeries.from_folder(copy)
    assert "other.tif" in str(error.value)


@pytest.mark.filterwarnings("ignore:Striped GeoTIFFs")
def test_unreadable_files(tmp_path):
    data = np.ones((1, 200, 200), "uint8")
    # no blocksize for a file of strips
    write(tmp_path / "strips.tif", data, X, Y, tiled=False, blockxsize=200)
    with pytest.raises(ValueError, match="strips.tif.*no internal tiles"):
        rh.RasterSeries.from_folder(tmp_path)
    (tmp_path / "strips.tif").write_text("not an image")
    with pytest.raises(ValueError, match="cannot read .*strips.tif"):
        rh.RasterSeries.from_folder(tmp_path)


def test_parquet_can_be_moved_with_the_tiles(tmp_path, folder):
    copy = shutil.copytree(folder, tmp_path / "a" / "tiles")
    series = rh.RasterSeries.from_folder(copy, bands=["red", "green", "blue"])
    series.to_parquet(tmp_path / "a" / "index.parquet")
    assert rh.RasterSeries.from_parquet(tmp_path / "a" / "index.parquet") == series
    # no absolute path in the file
    assert str(tmp_path).encode() not in (tmp_path / "a/index.parquet").read_bytes()

    (tmp_path / "a").rename(tmp_path / "b")
    moved = rh.RasterSeries.from_parquet(tmp_path / "b" / "index.parquet")
    assert moved != series
    assert moved.sample(centers([0], [0])).notna().all(axis=None)
    # a normal GeoParquet file
    assert len(gpd.read_parquet(tmp_path / "b" / "index.parquet")) == 5


def test_from_another_parquet(tmp_path, series):
    series.tiles.to_parquet(tmp_path / "other.parquet")
    with pytest.raises(ValueError, match="to_parquet"):
        rh.RasterSeries.from_parquet(tmp_path / "other.parquet")


def test_equality(series, folder):
    assert series == rh.RasterSeries.from_folder(folder, bands=["red", "green", "blue"])
    assert series != rh.RasterSeries.from_folder(folder)
    part = rh.RasterSeries(
        series.grid, series.tiles.head(2), series.bands, series.dtype
    )
    assert series != part and len(part) == 2
    with pytest.raises(TypeError):
        hash(series)


def test_nan_nodata(tmp_path):
    data = np.ones((1, 200, 200), "float32")
    write(tmp_path / "a.tif", data, X, Y, nodata=float("nan"))
    series = rh.RasterSeries.from_folder(tmp_path)
    series.to_parquet(tmp_path / "index.parquet")
    assert rh.RasterSeries.from_parquet(tmp_path / "index.parquet") == series


# --- sample -------------------------------------------------------------


def test_sample_every_part_of_the_tiles(series, image):
    rng = np.random.default_rng(1)
    rows, cols = rng.integers(0, 400, 5000), rng.integers(0, 600, 5000)
    index = pd.MultiIndex.from_arrays([rng.permutation(5000), rows])
    found = series.sample(centers(rows, cols, index=index))
    assert found.index.equals(index)
    assert list(found) == ["red", "green", "blue"]
    assert set(map(str, found.dtypes)) == {"uint16[pyarrow]"}
    missing = (rows >= 200) & (cols >= 400)
    assert found["red"].isna().tolist() == missing.tolist()
    np.testing.assert_array_equal(
        found[~missing].to_numpy(dtype="uint16"),
        image[:, rows[~missing], cols[~missing]].T,
    )


def test_sample_reads_each_block_once(series, monkeypatch):
    read = []
    original = _reader._fetch

    async def fetch(file, xy):
        read.extend((file.path, *block) for block in xy)
        return await original(file, xy)

    monkeypatch.setattr(_reader, "_fetch", fetch)
    # 4 pixels around the corner of 4 tiles, 100 times each
    series.sample(centers([199, 199, 200, 200] * 100, [199, 200, 199, 200] * 100))
    assert len(read) == len(set(read)) == 4


def test_sample_small_batches(series, image, monkeypatch):
    rows, cols = np.arange(0, 200), np.arange(0, 600, 3)
    expected = series.sample(centers(rows, cols))
    monkeypatch.setattr(_reader, "_BATCH_BYTES", 1)
    pd.testing.assert_frame_equal(series.sample(centers(rows, cols)), expected)
    raster = series.read(bounds(0, 0, 200, 600))
    np.testing.assert_array_equal(raster.data, image[:, :200])


def test_sample_bands_and_crs(series, image):
    points = centers([10, 250], [20, 30]).to_crs("EPSG:4326")
    found = series.sample(points, bands=["blue", "red"])
    assert list(found) == ["blue", "red"]
    assert found["blue"].tolist() == image[2, [10, 250], [20, 30]].tolist()
    with pytest.raises(ValueError, match="no bands"):
        series.sample(points, bands=["infrared"])


def test_sample_coordinates(series, monkeypatch):
    points = centers([10, 250, 9000], [20, 30, 9000])
    table = pd.DataFrame({"x": points.x, "y": points.y, "other": 1})
    table.loc[len(table)] = [None, None, 1]
    expected = series.sample(points)

    found = series.sample(table)
    pd.testing.assert_frame_equal(found.iloc[:3], expected)
    assert found.iloc[3].isna().all()
    # the tiles too far apart for a table
    monkeypatch.setattr("rasterhelpers.series._MAX_LOOKUP", 0)
    other = rh.RasterSeries(
        series.grid, series.tiles, series.bands, series.dtype, series.nodata
    )
    pd.testing.assert_frame_equal(other.sample(points), expected)
    with pytest.raises(TypeError, match="columns x and y"):
        series.sample(table[["x"]])


def test_sample_without_data(series, tmp_path):
    points = gpd.GeoSeries(
        [None, shapely.Point(), shapely.Point(0, 0)], crs="EPSG:2154"
    )
    with rh.report(tmp_path / "report.log"):
        assert series.sample(points).isna().all(axis=None)
    assert "3 points, 3 out of the tiles" in (tmp_path / "report.log").read_text()
    assert series.sample(points.iloc[:0]).shape == (0, 3)


# --- read ---------------------------------------------------------------


@pytest.mark.parametrize(
    "window",
    [(0, 0, 200, 200), (150, 150, 100, 130), (63, 64, 1, 1), (0, 0, 400, 600)],
)
def test_read(series, image, window):
    row, col, height, width = window
    raster = series.read(bounds(*window))
    part = slice(row, row + height), slice(col, col + width)
    there = np.ones((400, 600), bool)
    there[200:, 400:] = False
    assert raster.data.dtype == "uint16"
    assert raster.bounds == bounds(*window)
    np.testing.assert_array_equal(raster.valid, there[part])
    np.testing.assert_array_equal(raster.data, (image * there)[:, *part])


def test_read_out_of_the_tiles(series, tmp_path):
    with rh.report(tmp_path / "report.log"):
        raster = series.read((0, 0, 10, 10))
    assert raster.shape == (20, 20)
    assert not raster.valid.any() and not raster.data.any()
    assert "1 tiles of 1 are missing" in (tmp_path / "report.log").read_text()


def test_read_past_the_top_left(series, image):
    raster = series.read(bounds(0, 0, 10, 10), margin=5)
    assert raster.shape == (30, 30)
    assert raster.valid.sum() == 20 * 20
    np.testing.assert_array_equal(raster.data[:, 10:, 10:], image[:, :20, :20])


def test_read_a_polygon(series, image):
    polygon = shapely.LineString(
        [(X + 80, Y - 80), (X + 125, Y - 115)]  # across 4 tiles
    ).buffer(5)
    raster = series.read(polygon, bands=["green"])
    assert raster.bands == ["green"]
    x0, y0, x1, y1 = raster.bounds
    row, col = round((Y - y1) / RESOLUTION), round((x0 - X) / RESOLUTION)
    height, width = raster.shape
    # all the pixels are read, those of the polygon are valid
    np.testing.assert_array_equal(
        raster["green"], image[1, row : row + height, col : col + width]
    )
    assert raster.valid.sum() == pytest.approx(polygon.area / RESOLUTION**2, rel=0.02)

    area = gpd.GeoDataFrame(geometry=[polygon], crs="EPSG:2154")
    assert series.read(area, bands=["green"]).equals(raster)


def test_read_with_a_factor(series, image):
    raster = series.read(bounds(196, 196, 8, 8), factor=4)
    assert raster.resolution == 2.0
    expected = image[:, 196:204, 196:204].reshape(3, 2, 4, 2, 4).mean(axis=(2, 4))
    np.testing.assert_array_equal(raster.data, np.rint(expected))
    # the squares do not depend on the area
    moved = series.read(bounds(197, 198, 6, 5), factor=4)
    assert moved.equals(raster)


def test_read_errors(series):
    area = bounds(0, 0, 20, 20)
    with pytest.raises(ValueError, match="max_pixels"):
        series.read(area, max_pixels=399)
    assert series.read(area, max_pixels=400).shape == (20, 20)
    assert series.read(area, max_pixels=None).shape == (20, 20)
    with pytest.raises(ValueError, match="factor"):
        series.read(area, factor=0)
    with pytest.raises(ValueError, match="not a polygon"):
        series.read(shapely.LineString([(X, Y), (X + 1, Y)]))


def test_read_and_sample_in_a_running_loop(series):
    async def main():
        return len(series.sample(centers([0], [0]))), series.read(bounds(0, 0, 2, 2))

    count, raster = asyncio.run(main())
    assert count == 1 and raster.shape == (2, 2)


# --- pixels without data, formats ---------------------------------------


def check(series, data, valid):
    """The image and the points give these values."""
    raster = series.read(series.bounds)
    np.testing.assert_array_equal(raster.valid, valid)
    np.testing.assert_array_equal(raster.data[:, valid], data[:, valid])
    rows, cols = (a.ravel()[::7] for a in np.indices(valid.shape))
    found = series.sample(centers(rows, cols))
    known = valid[rows, cols]
    assert found.notna().all(axis=1).tolist() == known.tolist()
    np.testing.assert_array_equal(
        found[known].to_numpy(dtype=data.dtype), data[:, rows, cols].T[known]
    )


@pytest.mark.parametrize("interleave", ["pixel", "band"])
def test_internal_mask(tmp_path, image, interleave):
    masks = np.random.default_rng(2).random((400, 600)) > 0.3
    # a whole block without data
    masks[:64, :64] = False
    write_tiles(tmp_path / "t", image, masks=masks, interleave=interleave)
    check(rh.RasterSeries.from_folder(tmp_path / "t"), image, masks)


@pytest.mark.parametrize("nodata", [-9999.0, float("nan"), -3.4028234663852886e38])
def test_float_nodata(tmp_path, nodata):
    data = np.random.default_rng(3).random((1, 400, 400), dtype="float32")
    empty = data[0] > 0.8
    data[0, empty] = nodata
    write_tiles(tmp_path / "t", data, nodata=nodata, compress="zstd", predictor=3)
    check(rh.RasterSeries.from_folder(tmp_path / "t"), data, ~empty)


def test_nodata_in_one_band_is_a_value(tmp_path):
    data = np.ones((2, 200, 200), "uint8")
    data[0, :100] = 0
    data[1, :50] = 0
    write_tiles(tmp_path / "t", data, nodata=0)
    valid = np.ones((200, 200), bool)
    valid[:50] = False
    series = rh.RasterSeries.from_folder(tmp_path / "t")
    check(series, data, valid)
    # the same pixels are valid when one band is read
    assert series.read(series.bounds, bands="band_1").valid.sum() == valid.sum()


def test_blocks_which_are_not_stored(tmp_path):
    data = np.zeros((1, 200, 200), "int16")
    data[0, 100:, 100:] = 5
    write_tiles(tmp_path / "t", data, nodata=0, sparse_ok=True)
    check(rh.RasterSeries.from_folder(tmp_path / "t"), data, data[0] == 5)


def test_names_with_accents_and_symbols(tmp_path):
    data = np.full((1, 200, 200), 3, "uint8")
    write(tmp_path / "dalle é #1% ~ok.tif", data, X, Y)
    series = rh.RasterSeries.from_folder(tmp_path)
    assert series.sample(centers([1], [1]))["band_1"].tolist() == [3]


def test_a_file_which_changes(tmp_path):
    path = tmp_path / "a.tif"
    write(path, np.full((1, 200, 200), 3, "uint8"), X, Y)
    series = rh.RasterSeries.from_folder(tmp_path)
    assert series.sample(centers([1], [1]))["band_1"].tolist() == [3]
    write(path, np.full((1, 200, 200), 4, "uint8"), X, Y)
    status = os.stat(path)
    os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns + 1))
    assert series.sample(centers([1], [1]))["band_1"].tolist() == [4]
    write(path, np.full((2, 200, 200), 4, "uint8"), X, Y)
    with pytest.raises(ValueError, match="has changed"):
        series.sample(centers([1], [1]))
    path.unlink()
    with pytest.raises(FileNotFoundError):
        series.sample(centers([1], [1]))


# --- JPEG images averaged while decoding -------------------------------------


@pytest.fixture(scope="module")
def smooth():
    """An image with waves of all the colors, 400 x 600 pixels, as a photograph."""
    row, col = np.mgrid[:400, :600]
    waves = [np.sin(row / a) + np.cos(col / b) for a, b in ((9, 14), (17, 8), (11, 23))]
    return np.stack([(127 + 60 * w).astype("uint8") for w in waves])


JPEG = {"compress": "jpeg", "photometric": "ycbcr", "jpeg_quality": 90}


def exact(series, monkeypatch, *args, **options):
    """The same image without the reduced decoding."""
    with monkeypatch.context() as patch:
        patch.setattr(_reader, "_JPEG_FACTORS", ())
        return series.read(*args, **options)


@pytest.mark.parametrize("factor", [2, 4, 8])
@pytest.mark.parametrize("bands", [3, 1])
def test_jpeg_is_averaged_while_decoding(tmp_path, smooth, monkeypatch, factor, bands):
    options = JPEG if bands == 3 else JPEG | {"photometric": "minisblack"}
    write_tiles(tmp_path / "t", smooth[:bands], missing={(1, 1)}, **options)
    series = rh.RasterSeries.from_folder(tmp_path / "t")
    # across the tiles, and out of them
    area = (ORIGIN[0] - 20, ORIGIN[1] - 170, ORIGIN[0] + 230, ORIGIN[1] - 13)

    image = series.read(area, factor=factor)
    plain = exact(series, monkeypatch, area, factor=factor)

    assert image.origin == plain.origin and image.resolution == plain.resolution
    assert (image.valid == plain.valid).all() and 0 < image.valid.mean() < 1
    gap = np.abs(image.data.astype(int) - plain.data)[:, image.valid]
    assert gap.mean() < 1.5 and gap.max() < 12
    assert (image.data[:, ~image.valid] == 0).all()


def test_jpeg_blocks_with_a_mask(tmp_path, smooth, monkeypatch):
    mask = np.ones((400, 600), dtype=bool)
    mask[:70, :101] = False
    masks = (mask * 255).astype("uint8")
    write_tiles(tmp_path / "t", smooth, masks=masks, **JPEG)
    series = rh.RasterSeries.from_folder(tmp_path / "t")

    image = series.read(series.bounds, factor=4)
    plain = exact(series, monkeypatch, series.bounds, factor=4)

    assert (image.valid == plain.valid).all() and not image.valid.all()
    # the block with some pixels without data is averaged as before
    assert (image.data[:, :32, 16:32] == plain.data[:, :32, 16:32]).all()
    assert np.abs(image.data.astype(int) - plain.data).mean() < 1.5


def test_groups_of_jpeg_images(tmp_path, smooth):
    write_tiles(tmp_path / "t", smooth, **JPEG)
    series = rh.RasterSeries.from_folder(tmp_path / "t")
    windows = series.windows(series.bounds, size=20, overlap=4, factor=4)

    for label, _, image in next(iter(series.groups(windows, factor=4))):
        alone = series.read(windows.geometry[label], factor=4)
        assert (image.data == alone.data).all() and (image.valid == alone.valid).all()


@pytest.mark.parametrize(
    "factor, options",
    [
        (3, JPEG),
        (16, JPEG),
        (4, {"compress": "deflate"}),
        # the decoder would take its colors for another space
        (4, {"compress": "jpeg", "photometric": "rgb"}),
        (4, JPEG | {"nodata": 0}),
    ],
)
def test_other_images_are_averaged_after_the_decoding(
    tmp_path, smooth, monkeypatch, factor, options
):
    write_tiles(tmp_path / "t", smooth, **options)
    series = rh.RasterSeries.from_folder(tmp_path / "t")

    image = series.read(series.bounds, factor=factor)

    plain = exact(series, monkeypatch, series.bounds, factor=factor)
    assert (image.data == plain.data).all() and (image.valid == plain.valid).all()
