"""Computations, tables and files of Raster, compared with numpy and rasterio."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import pytest
import rasterio
import shapely
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

import rasterhelpers as rh

rng = np.random.default_rng(0)
X, Y = 890000.0, 6250000.0


def make(data, valid=None, **changes):
    data = np.asarray(data)
    data = data[None] if data.ndim == 2 else data
    values = {
        "data": data,
        "valid": np.ones(data.shape[1:], bool) if valid is None else np.array(valid),
        "crs": pyproj.CRS("EPSG:2154"),
        "origin": (X, Y),
        "resolution": 0.5,
        "bands": [f"band_{i + 1}" for i in range(len(data))],
    }
    return rh.Raster(**(values | changes))


@pytest.fixture
def raster():
    data = rng.integers(0, 200, (2, 60, 80), dtype="uint8")
    return make(data, rng.random((60, 80)) > 0.2, bands=["red", "green"])


# --- operators ----------------------------------------------------------


def test_operators(raster):
    half = raster / 2
    assert isinstance(half, rh.Raster) and half.bands == ["red", "green"]
    np.testing.assert_array_equal(half.data, raster.data / 2)
    np.testing.assert_array_equal((1 - half).data, 1 - raster.data / 2)
    np.testing.assert_array_equal((raster == 7).data, raster.data == 7)
    np.testing.assert_array_equal(
        ((raster > 3) & (raster < 9)).data[0], (raster["red"] > 3) & (raster["red"] < 9)
    )
    np.testing.assert_array_equal(np.sqrt(raster).data, np.sqrt(raster.data))
    quotient, rest = divmod(raster, 7)
    np.testing.assert_array_equal((quotient * 7 + rest).data, raster.data)
    assert half.origin == raster.origin and half.resolution == raster.resolution


def test_two_rasters(raster):
    some = np.arange(80 * 60).reshape(60, 80) % 3 > 0
    one = raster[["red"]].with_data(raster["red"], some)
    result = raster.astype("int16") - one
    np.testing.assert_array_equal(result.valid, raster.valid & one.valid)
    assert result.bands == ["red", "green"] and not result["red"].any()
    assert (one - raster.astype("int16")).bands == ["red", "green"]
    with pytest.raises(ValueError, match="align"):
        raster + rh.Raster(
            raster.data, raster.valid, raster.crs, (X + 0.5, Y), 0.5, raster.bands
        )
    three = make(np.zeros((3, 60, 80)))
    with pytest.raises(ValueError, match="bands"):
        raster + three


def test_not_a_number_has_no_data():
    result = make([[0.0, 1.0]]) / make([[0.0, 0.0]])
    assert result.valid.tolist() == [[False, True]]
    assert np.isinf(result.data[0, 0, 1])


def test_with_data(raster):
    edges = raster.with_data(raster["red"] > 100)
    assert edges.bands == ["band_1"] and edges.data.dtype == bool
    assert raster.with_data(raster["red"], bands=["gray"]).bands == ["gray"]
    with pytest.raises(ValueError, match="valid has the shape"):
        raster.with_data(np.zeros((3, 3)))


# --- position -----------------------------------------------------------


def test_crop(raster):
    part = raster.crop((X + 5, Y - 20, X + 10, Y - 10))
    assert part.bounds == (X + 5, Y - 20, X + 10, Y - 10)
    np.testing.assert_array_equal(part.data, raster.data[:, 20:40, 10:20])
    np.testing.assert_array_equal(part.valid, raster.valid[20:40, 10:20])
    # past the edge
    assert raster.crop((X - 5, Y - 1, X + 1, Y + 9), margin=1).shape == (4, 4)
    with pytest.raises(ValueError, match="outside"):
        raster.crop((0, 0, 1, 1))


def test_crop_a_polygon(raster):
    circle = shapely.Point(X + 20, Y - 15).buffer(6)
    part = raster.crop(gpd.GeoSeries([circle], crs="EPSG:2154").to_crs(4326))
    outside = geometry_mask([circle], part.shape, Affine(*part.transform))
    known = raster.crop(part.bounds).valid
    assert (part.valid != (known & ~outside)).sum() <= 2


# --- resolution and projection ------------------------------------------


@pytest.mark.parametrize("how", ["mean", "sum", "min", "max"])
@pytest.mark.parametrize("dtype", ["uint8", "int32", "float32"])
def test_coarsen(how, dtype):
    data = rng.integers(0, 200, (2, 13, 9)).astype(dtype)
    valid = rng.random((13, 9)) > 0.5
    valid[:4, :4] = False
    result = make(data, valid).coarsen(4, how)
    assert result.shape == (3, 2) and result.resolution == 2.0
    assert result.origin == (X, Y)
    assert not result.valid[0, 0]
    for row, col in zip(*np.nonzero(result.valid), strict=True):
        square = slice(row * 4, row * 4 + 4), slice(col * 4, col * 4 + 4)
        expected = getattr(data[0][square][valid[square]].astype(float), how)()
        if how == "mean" and dtype != "float32":
            expected = np.rint(expected)
        assert result.data[0, row, col] == pytest.approx(expected, rel=1e-6)
    # a sum of uint8 is not a uint8
    assert (result.data.dtype == dtype) == (how != "sum")


def test_coarsen_errors(raster):
    with pytest.raises(ValueError, match="how"):
        raster.coarsen(2, "median")
    with pytest.raises(ValueError, match="factor"):
        raster.coarsen(61)


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
@pytest.mark.parametrize("crs", ["EPSG:2154", "EPSG:3944"])
def test_align_is_the_same_as_rasterio(method, crs):
    y, x = np.mgrid[0:120, 0:150]
    data = (np.sin(x / 9) * np.cos(y / 7) * 50).astype("float64")
    source = make(data)
    corner = gpd.GeoSeries.from_xy([X + 10.13], [Y - 9.21], crs=2154).to_crs(crs)
    origin = (corner.x[0], corner.y[0])
    other = make(
        np.zeros((90, 100)), crs=pyproj.CRS(crs), origin=origin, resolution=0.3
    )
    found = source.align(other, method)
    assert found._check_position(other) is None and other._check_position(found) is None
    expected = np.full((90, 100), np.nan)
    reproject(
        data,
        expected,
        src_transform=Affine(*source.transform),
        src_crs="EPSG:2154",
        dst_transform=Affine(*other.transform),
        dst_crs=crs,
        dst_nodata=np.nan,
        resampling=Resampling[method],
        tolerance=0,
    )
    assert found.valid.all()
    if method == "bilinear":
        np.testing.assert_allclose(found.data[0], expected, atol=1e-3)
    else:
        # but for the points at the same distance of two pixels
        assert (found.data[0] != expected).mean() < 0.005


def test_align_without_data():
    data = np.arange(16, dtype="uint8").reshape(4, 4) * 10
    valid = np.ones((4, 4), bool)
    valid[0, 0] = False
    data[0, 0] = 255
    source = make(data, valid)
    # the same position gives the same pixels
    same = source.align(source)
    np.testing.assert_array_equal(same.valid, valid)
    np.testing.assert_array_equal(same.data[0][valid], data[valid])
    # the pixel without data is not used by its neighbors
    fine = source.align(make(np.zeros((16, 16)), resolution=0.25))
    assert fine.data[0][fine.valid].max() == 150
    assert not fine.valid[:2, :2].any() and not fine.valid[8:].any()
    assert fine.valid.sum() == 64 - 4
    with pytest.raises(ValueError, match="method"):
        source.align(source, "cubic")


# --- statistics ---------------------------------------------------------


def test_stats(raster):
    stats = raster.stats()
    assert list(stats.index) == ["red", "green"]
    values = raster["green"][raster.valid]
    assert stats.loc["green", "count"] == len(values)
    for name in ("mean", "std", "min", "median", "max"):
        assert stats.loc["green", name] == pytest.approx(getattr(np, name)(values))
    assert raster.stats("sum").loc["red", "sum"] == raster["red"][raster.valid].sum()
    empty = make([[np.nan, 1.0]], [[True, False]]).stats()
    assert empty["count"].tolist() == [0] and empty["mean"].isna().all()
    with pytest.raises(ValueError, match="no functions"):
        raster.stats(["mode"])


def test_zonal(raster):
    polygons = gpd.GeoDataFrame(
        {"id": range(5)},
        index=list("abcde"),
        geometry=[
            shapely.Point(X + 10, Y - 10).buffer(5),
            shapely.box(X - 9, Y - 9, X + 6, Y + 9),  # past the edge, overlaps a
            shapely.box(0, 0, 1, 1),
            None,
            shapely.Polygon(),
        ],
        crs="EPSG:2154",
    )
    zonal = raster.zonal(polygons, ["count", "mean"])
    assert list(zonal) == ["red_count", "red_mean", "green_count", "green_mean"]
    assert list(zonal.index) == list("abcde")
    for name in "ab":
        out = geometry_mask(
            [polygons.geometry[name]], raster.shape, Affine(*raster.transform)
        )
        values = raster["green"][~out & raster.valid]
        assert zonal.loc[name, "green_count"] == len(values)
        assert zonal.loc[name, "green_mean"] == pytest.approx(values.mean())
    assert zonal["red_count"].tolist()[2:] == [0, 0, 0]
    assert zonal["red_mean"].isna().tolist() == [False, False, True, True, True]
    pd.testing.assert_frame_equal(
        raster.zonal(polygons.to_crs("EPSG:3944"), ["count"]),
        zonal[["red_count", "green_count"]],
    )
    assert raster.zonal(polygons.iloc[:0]).shape == (0, 12)
    with pytest.raises(ValueError, match="must be polygons"):
        raster.zonal(polygons.centroid.head(1))


# --- tables -------------------------------------------------------------


def test_frame_and_back(raster):
    frame = raster.to_frame()
    assert len(frame) == raster.valid.sum()
    assert str(frame["red"].dtype) == "uint8[pyarrow]"
    back = rh.Raster.from_frame(frame.sample(frac=1, random_state=0), 2154, 0.5)
    assert back.data.dtype == "uint8"
    # the lines and columns without valid pixels at the edges are lost
    same = raster.crop(back.bounds)
    np.testing.assert_array_equal(back.valid, same.valid)
    np.testing.assert_array_equal(back.data[:, back.valid], same.data[:, same.valid])


def test_from_frame_with_empty_values():
    frame = pd.DataFrame(
        {
            "e": [100, 300, 500],
            "n": [100, 100, 300],
            "men": pd.array([1, None, None], dtype="int64[pyarrow]"),
            "women": pd.array([1, 2, None], dtype="int64[pyarrow]"),
        }
    )
    raster = rh.Raster.from_frame(frame, "EPSG:3035", 200, x="e", y="n")
    assert raster.shape == (2, 3) and raster.origin == (0.0, 400.0)
    assert raster.valid.tolist() == [[False] * 3, [True, True, False]]
    assert np.isnan(raster["men"][1, 1]) and raster["women"][1, 1] == 2


@pytest.mark.parametrize(
    "x, message, limit",
    [
        ([0, 1, 2.3], "not on a grid", None),
        ([0, 1, 1], "same pixel", None),
        ([0, 1, None], "empty", None),
        ([0, 1, 900], "max_pixels", 800),
    ],
)
def test_from_frame_errors(x, message, limit):
    frame = pd.DataFrame({"x": x, "y": 0, "value": 1})
    with pytest.raises(ValueError, match=message):
        rh.Raster.from_frame(frame, 2154, 1, max_pixels=limit)


def test_from_frame_text():
    with pytest.raises(ValueError, match="numbers"):
        rh.Raster.from_frame(pd.DataFrame({"x": [0], "y": [0], "a": ["b"]}), 2154, 1)


def test_to_geodataframe(raster):
    points = raster.to_geodataframe()
    assert points.crs == raster.crs and list(points) == ["red", "green", "geometry"]
    squares = raster.to_geodataframe(squares=True)
    assert np.allclose(squares.area, 0.25)
    assert shapely.equals_exact(
        squares.centroid.array, points.geometry.array, 1e-6
    ).all()


# --- files --------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint16", "float32", "float64"])
@pytest.mark.parametrize("count", [1, 2, 3, 5])
@pytest.mark.parametrize("crs", ["EPSG:2154", "EPSG:4326"])
def test_to_tiff(tmp_path, dtype, count, crs):
    data = (rng.random((count, 300, 300)) * 100 + 1).astype(dtype)
    valid = rng.random((300, 300)) > 0.2
    names = ["é <a>", "b", "c", "d", "e"][:count]
    origin = (5.0, 43.0) if crs == "EPSG:4326" else (X, Y)
    raster = make(data, valid, crs=pyproj.CRS(crs), bands=names, origin=origin)
    raster.to_tiff(tmp_path / "a.tif", nodata=None if "float" in dtype else 0)
    with rasterio.open(tmp_path / "a.tif") as file:
        assert file.crs == crs and file.descriptions == tuple(names)
        assert tuple(file.transform)[:6] == raster.transform
        assert file.block_shapes[0] == (256, 256)
        np.testing.assert_array_equal(file.read(1, masked=True).mask, ~valid)
        np.testing.assert_array_equal(file.read()[:, valid], data[:, valid])
    series = rh.RasterSeries.from_folder(tmp_path, bands=names)
    back = series.read(series.bounds)
    np.testing.assert_array_equal(back.valid, valid)
    np.testing.assert_array_equal(back.data[:, valid], data[:, valid])


def test_to_tiff_nodata(tmp_path):
    data = np.arange(4, dtype="uint8").reshape(2, 2)
    raster = make(data, [[True, True], [True, False]])
    with pytest.raises(ValueError, match="give a nodata"):
        raster.to_tiff(tmp_path / "a.tif")
    with pytest.raises(ValueError, match="valid pixels have"):
        raster.to_tiff(tmp_path / "a.tif", nodata=1)
    for value in (-1, 0.5):
        with pytest.raises(ValueError, match="not a uint8"):
            raster.to_tiff(tmp_path / "a.tif", nodata=value)
    assert not list(tmp_path.iterdir())
    make(data).to_tiff(tmp_path / "a.tif")
    (make(data) > 1).to_tiff(tmp_path / "b.tif")
    with rasterio.open(tmp_path / "b.tif") as file:
        assert file.read(1).tolist() == [[0, 0], [1, 1]] and file.nodata is None


def test_to_tiff_needs_a_code(tmp_path):
    crs = pyproj.CRS("+proj=laea +lat_0=43.2 +lon_0=5.3 +ellps=GRS80")
    with pytest.raises(ValueError, match="EPSG"):
        make(np.zeros((2, 2)), crs=crs).to_tiff(tmp_path / "a.tif")


def test_plot(raster):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    ax = raster.plot("green", cmap="gray")
    assert ax.images[0].get_extent() == [X, X + 40, Y - 30, Y]
    assert raster.plot(ax=ax) is ax
    colors = make(np.zeros((3, 4, 4), "uint8")).plot()
    assert colors.images[0].get_array().shape == (4, 4, 4)
