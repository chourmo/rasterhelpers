import numpy as np
import pyproj
import pytest
import shapely
from affine import Affine
from rasterio.features import geometry_mask

from rasterhelpers import Raster
from rasterhelpers import _pixels as module


def make(data=None, **changes):
    data = np.arange(24, dtype="uint8").reshape(2, 3, 4) if data is None else data
    values = {
        "data": data,
        "valid": np.ones(data.shape[1:], dtype=bool),
        "crs": pyproj.CRS("EPSG:2154"),
        "origin": (100.0, 200.0),
        "resolution": 0.5,
        "bands": ["a", "b"],
    }
    return Raster(**(values | changes))


def test_position():
    raster = make()
    assert raster.shape == (3, 4)
    assert raster.bounds == (100.0, 198.5, 102.0, 200.0)
    a, _, x, _, e, y = raster.transform
    assert (x + 4 * a, y + 3 * e) == (102.0, 198.5)


def test_bands_and_numpy():
    raster = make()
    assert np.shares_memory(raster["b"], raster.data)
    assert raster["b"][0, 0] == 12
    assert raster[["b", "a"]].bands == ["b", "a"]
    assert raster[["b"]].data[0, 0, 0] == 12
    assert np.asarray(raster).shape == (2, 3, 4)
    assert np.asarray(raster, dtype="float32").dtype == "float32"
    with pytest.raises(KeyError, match="no bands"):
        raster["c"]


def test_equals():
    assert make().equals(make())
    assert not make().equals(make(origin=(0.0, 200.0)))
    assert not make().equals(make(valid=np.zeros((3, 4), dtype=bool)))
    assert not make().equals("raster")
    nan = np.full((2, 3, 4), np.nan)
    assert make(nan).equals(make(nan.copy()))
    # == compares the pixels: it must not be used as a test by mistake
    with pytest.raises(ValueError, match="equals"):
        assert make() == make()
    with pytest.raises(TypeError):
        hash(make())


def test_repr():
    text = repr(make())
    assert "4 x 3 pixels" in text and "EPSG:2154" in text and "valid=100.0%" in text


def test_wrong_shapes():
    with pytest.raises(ValueError, match="bands"):
        make(bands=["a"])
    with pytest.raises(ValueError, match="valid"):
        make(valid=np.ones((4, 3), dtype=bool))


@pytest.mark.parametrize("shape", [(500, 700), (64, 64), (1, 1), (65, 129)])
@pytest.mark.parametrize("seed", range(4))
def test_inside_is_the_same_as_rasterio(shape, seed):
    rng = np.random.default_rng(seed)
    height, width = shape
    x = rng.uniform(-0.2, 1.2, (12, 2)) * (width * 0.05, -height * 0.05)
    lines = shapely.linestrings(x.reshape(6, 2, 2))
    polygon = shapely.union_all(shapely.buffer(lines, height * 0.005))
    polygon = polygon.union(shapely.box(0, -height * 0.02, width * 0.03, 0))
    expected = geometry_mask(
        [polygon], shape, Affine(0.05, 0, 0, 0, -0.05, 0), invert=True
    )
    found = module.inside(polygon, (0.0, 0.0), 0.05, shape)
    # the same but for the pixels whose center is on the outline
    assert (found != expected).sum() <= 1


def test_reduce(monkeypatch):
    data = np.random.default_rng(0).integers(0, 255, (2, 12, 8), dtype="uint8")
    valid = np.random.default_rng(1).random((12, 8)) > 0.4
    valid[:4, :4] = False
    expected = np.zeros((2, 3, 2))
    for y in range(3):
        for x in range(2):
            part = slice(y * 4, y * 4 + 4), slice(x * 4, x * 4 + 4)
            if valid[part].any():
                expected[:, y, x] = np.rint(data[:, *part][:, valid[part]].mean(axis=1))
            else:
                expected[:, y, x] = 7
    # in one part, then row by row
    for chunk in (module._CHUNK, 1):
        monkeypatch.setattr(module, "_CHUNK", chunk)
        out, out_valid = module.reduce(data, valid, 4, 7)
        assert out.dtype == "uint8"
        np.testing.assert_array_equal(out, expected)
        assert out_valid.tolist() == [[False, True], [True, True], [True, True]]
