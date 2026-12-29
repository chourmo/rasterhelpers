import json
import pickle

import geopandas as gpd
import numpy as np
import pytest
import shapely
from conftest import CRS, ORIGIN, RESOLUTION, write_tiles

import rasterhelpers as rh
from rasterhelpers.model import unique

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

LEFT, TOP = ORIGIN
SIZE = 32


def save(path, nodes, put, out, constants=()):
    """Write a small model: the opset and IR of the oldest onnxruntime tested."""
    graph = helper.make_graph(
        nodes,
        "test",
        [helper.make_tensor_value_info("image", *put)],
        [helper.make_tensor_value_info("out", *out)],
        [numpy_helper.from_array(value, name) for name, value in constants],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


@pytest.fixture(scope="module")
def brightest(tmp_path_factory):
    """The scores are the bands: the class is the band with the highest value."""
    put = TensorProto.FLOAT, [1, 3, SIZE, SIZE]
    path = tmp_path_factory.mktemp("model") / "brightest.onnx"
    return save(path, [helper.make_node("Identity", ["image"], ["out"])], put, put)


def spots(path, version):
    """YOLO output with a candidate by pixel: a box of 6 x 4 pixels around it, whose
    score is its value, of the class 1."""
    count = SIZE * SIZE
    row, col = np.divmod(np.arange(count, dtype="float32"), SIZE)
    ones = np.ones(count, dtype="float32")
    box = np.stack([col + 0.5, row + 0.5, 6 * ones, 4 * ones], axis=1)[None]
    none, sure = np.zeros((1, count, 1), "float32"), np.ones((1, count, 1), "float32")
    parts = (
        ["box", "value", "none", "sure"] if version == 5 else ["box", "none", "value"]
    )
    nodes = [
        helper.make_node("Reshape", ["image", "flat"], ["value"]),
        helper.make_node("Concat", parts, ["joined"], axis=2),
        helper.make_node(
            "Transpose",
            ["joined"],
            ["out"],
            perm=[0, 1, 2] if version == 5 else [0, 2, 1],
        ),
    ]
    shape = [1, count, 7] if version == 5 else [1, 6, count]
    constants = [("flat", np.array([1, count, 1])), ("box", box), ("none", none)]
    if version == 5:
        constants.append(("sure", sure))
    put = TensorProto.FLOAT, [1, 1, SIZE, SIZE]
    return save(path, nodes, put, (TensorProto.FLOAT, shape), constants)


# --- windows --------------------------------------------------------------


@pytest.mark.parametrize(("overlap", "factor"), [(0, 1), (8, 1), (6, 2), (30, 3)])
def test_windows(series, overlap, factor):
    area = shapely.Point(LEFT + 120, TOP - 90).buffer(37)
    windows = series.windows(area, SIZE, overlap, factor)
    assert isinstance(windows, gpd.GeoDataFrame) and windows.crs == series.crs
    # the cores cover the area once
    core = windows["core"].to_numpy()
    assert shapely.area(shapely.union_all(core)) == pytest.approx(core_area(core))
    assert shapely.union_all(core).buffer(1e-6).covers(area)
    border = overlap / 2 * factor * RESOLUTION
    wider = shapely.bounds(core) + border * np.array([-1, -1, 1, 1])
    np.testing.assert_allclose(windows.bounds, wider, rtol=0, atol=1e-6)
    # the images have the size asked
    shapes = [
        image.shape
        for group in series.groups(windows, factor=factor)
        for _, _, image in group
    ]
    assert shapes == [(SIZE, SIZE)] * len(windows)


def core_area(core):
    return shapely.area(core).sum()


def test_windows_are_the_same_for_all_the_areas(series):
    one = series.windows((LEFT + 3, TOP - 50, LEFT + 60, TOP - 20), SIZE, 8)
    two = series.windows((LEFT + 20, TOP - 90, LEFT + 90, TOP - 30), SIZE, 8)
    shared = set(one.geometry.to_wkt()) & set(two.geometry.to_wkt())
    assert shared
    polygons = gpd.GeoSeries([shapely.box(LEFT + 3, TOP - 50, LEFT + 60, TOP - 20)])
    other = series.windows(polygons.set_crs(CRS), SIZE, 8)
    assert other.geometry.geom_equals(one.geometry).all()


@pytest.mark.parametrize("wrong", [{"size": 0}, {"overlap": 3}, {"overlap": SIZE}])
def test_windows_arguments(series, wrong):
    with pytest.raises(ValueError, match="number of pixels"):
        series.windows(series.bounds, **({"size": SIZE} | wrong))


# --- segment --------------------------------------------------------------


@pytest.mark.parametrize("factor", [1, 2])
def test_segment(series, brightest, factor):
    model = rh.Model(brightest, ["a", "b", "c"], RESOLUTION * factor)
    area = (LEFT + 11, TOP - 170, LEFT + 260, TOP - 7)
    cover = series.segment(model, area, overlap=8)
    image = series.read(area, factor=factor)
    assert cover.bands == ["class"] and cover.data.dtype == "uint8"
    assert cover.origin == image.origin and cover.resolution == image.resolution
    # a tile is missing
    assert (cover.valid == image.valid).all() and not image.valid.all()
    expected = image.data.astype("float32").argmax(axis=0)
    assert (cover["class"] == expected)[image.valid].all()
    assert cover.equals(series.segment(model, area, overlap=0, workers=1))


def test_segment_of_a_polygon(series, brightest):
    model = rh.Model(brightest, ["a", None, "c"], RESOLUTION)
    polygon = shapely.Point(LEFT + 100, TOP - 100).buffer(40)
    cover = series.segment(model, polygon, overlap=8)
    image = series.read(polygon)
    assert (cover.valid == image.valid).all()
    # a class without a name is never given
    expected = np.where(image["red"] >= image["blue"], 0, 2)
    assert (cover["class"] == expected)[cover.valid].all()
    share = (cover == 2).zonal(gpd.GeoSeries([polygon], crs=CRS), ["mean"])
    assert share.iloc[0, 0] == pytest.approx((expected == 2)[cover.valid].mean())


def test_mean_and_std(series, brightest):
    area = (LEFT + 10, TOP - 40, LEFT + 50, TOP - 10)
    image = series.read(area)
    mean, std = [0, 30_000, 10_000], [1, 2, 0.5]
    model = rh.Model(brightest, ["a", "b", "c"], RESOLUTION, mean=mean, std=std)
    scores = (image.data - np.reshape(mean, (3, 1, 1))) / np.reshape(std, (3, 1, 1))
    cover = series.segment(model, area, overlap=8)
    assert (cover["class"] == scores.astype("float32").argmax(axis=0)).all()
    # the order of the bands is that of the model
    bands = ["blue", "green", "red"]
    turned = rh.Model(brightest, ["c", "b", "a"], RESOLUTION, mean[::-1], std[::-1])
    other = series.segment(turned, area, bands=bands, overlap=8)
    assert (2 - other["class"] == cover["class"]).all()


def test_segment_errors(series, brightest):
    area = (LEFT, TOP - 50, LEFT + 50, TOP)
    with pytest.raises(ValueError, match="multiple"):
        series.segment(rh.Model(brightest, ["a", "b", "c"], 0.7), area)
    model = rh.Model(brightest, ["a", "b", "c"], RESOLUTION)
    with pytest.raises(ValueError, match="needs 3 bands"):
        series.segment(model, area, bands=["red"], overlap=8)
    with pytest.raises(ValueError, match="max_pixels"):
        series.segment(model, area, overlap=8, max_pixels=100)
    with pytest.raises(ValueError, match="2 classes"):
        series.segment(rh.Model(brightest, ["a", "b"], RESOLUTION), area, overlap=8)
    with pytest.raises(ValueError, match="YOLO"):
        series.detect(model, area, overlap=8)


# --- segment to a folder ----------------------------------------------------


AREAS = {
    "bounds": (LEFT + 11, TOP - 170, LEFT + 260, TOP - 7),
    "polygon": shapely.Point(LEFT + 120, TOP - 90).buffer(70),
    # beside the edge of a tile of 100 pixels, and two far parts
    "parts": shapely.MultiPolygon(
        [
            shapely.box(LEFT + 50, TOP - 30, LEFT + 80, TOP - 10),
            shapely.box(LEFT + 130, TOP - 120, LEFT + 150, TOP - 100),
        ]
    ),
}


@pytest.mark.parametrize("factor", [1, 2])
@pytest.mark.parametrize("name", AREAS)
def test_segment_to_folder(tmp_path, series, brightest, factor, name):
    model = rh.Model(brightest, ["a", None, "c"], RESOLUTION * factor)
    area = AREAS[name]
    folder = tmp_path / "new" / "cover"
    cover = series.segment_to_folder(model, folder, area, overlap=8, tile_size=100)
    assert cover.bands == ["class"] and cover.dtype == "uint8"
    assert cover.grid.resolution == RESOLUTION * factor
    # the same as segment, on both sides of the edges of the tiles
    once = series.segment(model, area, overlap=8)
    read = cover.read(area)
    assert read.origin == once.origin
    assert (read.valid == once.valid).all() and once.valid.any()
    assert (read["class"] == once["class"])[once.valid].all()
    # the tiles without anything of the area are not written
    boxes = cover.tiles.geometry
    assert boxes.intersects(shapely.box(*area) if name == "bounds" else area).all()
    assert not list(folder.glob("*.part"))


def test_segment_to_folder_goes_on(tmp_path, series, brightest, monkeypatch):
    model = rh.Model(brightest, ["a", "b", "c"], RESOLUTION)
    area = (LEFT, TOP - 100, LEFT + 100, TOP)
    options = {"overlap": 8, "tile_size": 100}
    whole = series.segment_to_folder(model, tmp_path / "a", area, **options)
    paths = sorted((tmp_path / "a").glob("*.tif"))
    assert len(paths) == 4
    expected = whole.read(area)
    paths[1].unlink()
    calls = []
    segment = rh.RasterSeries.segment
    monkeypatch.setattr(
        rh.RasterSeries,
        "segment",
        lambda *args: calls.append(args[2]) or segment(*args),
    )
    again = series.segment_to_folder(model, tmp_path / "a", area, **options)
    assert len(calls) == 1 and again.read(area).equals(expected)
    # not the tiles of another call
    with pytest.raises(ValueError, match="another call .area."):
        other = (LEFT, TOP - 100, LEFT + 90, TOP)
        series.segment_to_folder(model, tmp_path / "a", other, **options)
    with pytest.raises(ValueError, match="another call .classes."):
        named = rh.Model(brightest, ["a", "b", "d"], RESOLUTION)
        series.segment_to_folder(named, tmp_path / "a", area, **options)
    (tmp_path / "a" / "segment.json").unlink()
    with pytest.raises(ValueError, match="without segment.json"):
        series.segment_to_folder(model, tmp_path / "a", area, **options)


def test_segment_to_folder_errors(tmp_path, series, brightest):
    model = rh.Model(brightest, ["a", "b", "c"], RESOLUTION)
    far = (LEFT + 1000, TOP - 1050, LEFT + 1050, TOP - 1000)
    with pytest.raises(ValueError, match="no data"):
        series.segment_to_folder(model, tmp_path / "far", far, overlap=8)
    with pytest.raises(ValueError, match="tile_size"):
        series.segment_to_folder(model, tmp_path / "t", far, tile_size=0)
    many = rh.Model(brightest, [str(i) for i in range(256)], RESOLUTION)
    with pytest.raises(ValueError, match="255 classes"):
        series.segment_to_folder(many, tmp_path / "m", far)
    assert not (tmp_path / "t").exists() and not (tmp_path / "m").exists()


# --- detect ---------------------------------------------------------------


@pytest.fixture(scope="module")
def spotted(tmp_path_factory):
    """Black image with spots of one pixel, far from each other."""
    rng = np.random.default_rng(3)
    row, col = np.divmod(np.arange(20 * 30), 30)
    row = row * 20 + rng.integers(3, 17, len(row))
    col = col * 20 + rng.integers(3, 17, len(col))
    image = np.zeros((1, 400, 600), dtype="uint8")
    image[0, row, col] = rng.integers(130, 256, len(row))
    folder = write_tiles(tmp_path_factory.mktemp("spots") / "t", image)
    series = rh.RasterSeries.from_folder(folder, bands=["gray"])
    return series, row, col, image[0, row, col] / 255


@pytest.mark.parametrize("version", [5, 8])
@pytest.mark.parametrize("overlap", [8, 20])
def test_detect(tmp_path, spotted, version, overlap):
    series, row, col, value = spotted
    path = spots(tmp_path / "spots.onnx", version)
    model = rh.Model(path, ["no", "spot"], RESOLUTION, std=255)
    found = series.detect(model, series.bounds, score=0.6, overlap=overlap)
    assert list(found.columns) == ["class", "score", "geometry"]
    assert found.crs == series.crs and set(found["class"]) == {"spot"}
    # each object once, at its place
    seen = value >= 0.6
    x = LEFT + (col[seen] + 0.5) * RESOLUTION
    y = TOP - (row[seen] + 0.5) * RESOLUTION
    expected = shapely.box(x - 1.5, y - 1, x + 1.5, y + 1)
    i, j = shapely.STRtree(found.geometry).query(expected, "dwithin", distance=1e-6)
    same = shapely.equals_exact(expected[i], found.geometry.to_numpy()[j], 1e-3)
    assert len(found) == seen.sum() and sorted(i[same]) == list(range(seen.sum()))
    np.testing.assert_allclose(
        found["score"].to_numpy("float64")[j[same]], value[seen][i[same]], atol=1e-6
    )


def test_detect_in_a_polygon(tmp_path, spotted):
    series, row, col, _ = spotted
    model = rh.Model(spots(tmp_path / "m.onnx", 8), ["no", "spot"], 0.5, std=255)
    polygon = shapely.Point(LEFT + 150, TOP - 100).buffer(60)
    found = series.detect(model, polygon, overlap=8)
    x, y = LEFT + (col + 0.5) * RESOLUTION, TOP - (row + 0.5) * RESOLUTION
    assert len(found) == shapely.intersects_xy(polygon, x, y).sum()
    none = series.detect(model, polygon, score=1, overlap=8)
    assert none.empty and none.dtypes.astype(str).equals(found.dtypes.astype(str))
    unnamed = rh.Model(model.path, ["no", None], 0.5, std=255)
    assert series.detect(unnamed, polygon, overlap=8).empty
    with pytest.raises(ValueError, match="score"):
        series.detect(model, polygon, score=30)


def test_unique():
    box = [0, 0, 10, 10]
    boxes = np.array(
        [
            [*box, 0.5, 0],
            [1, 0, 11, 10, 0.9, 1],  # the same, better
            [8, 0, 18, 10, 0.8, 0],  # overlaps a little
            [2, 2, 4, 4, 0.7, 0],  # inside
            [50, 0, 60, 10, 0.1, 0],
        ]
    )
    assert unique(boxes)[:, 4].tolist() == [0.9, 0.8, 0.1]
    assert unique(np.empty((0, 6))).shape == (0, 6)


# --- description ----------------------------------------------------------


def test_json(tmp_path, brightest):
    model = rh.Model(brightest, ["é", None, "c"], 0.2, mean=[1, 2, 3], std=4)
    (tmp_path / "a").mkdir()
    model.to_json(tmp_path / "a" / "model.json")
    values = json.loads((tmp_path / "a" / "model.json").read_text(encoding="utf-8"))
    assert values["path"].startswith("..") and "providers" not in values
    read = rh.Model.from_json(tmp_path / "a" / "model.json", ["CPUExecutionProvider"])
    assert read.classes == model.classes and read.image_size == SIZE
    assert (read.mean, read.std, read.size) == ([1, 2, 3], 4, None)
    assert read.session.get_providers() == ["CPUExecutionProvider"]
    assert (
        repr(read)
        == "Model('brightest.onnx', classes=['é', None, 'c'], resolution=0.2)"
    )
    assert "_engine" not in vars(pickle.loads(pickle.dumps(read)))


def test_size(tmp_path, brightest):
    put = TensorProto.FLOAT, [1, 3, "rows", "cols"]
    path = tmp_path / "any.onnx"
    save(path, [helper.make_node("Identity", ["image"], ["out"])], put, put)
    assert rh.Model(path, ["a"], 1, size=64).image_size == 64
    with pytest.raises(ValueError, match="set size"):
        _ = rh.Model(path, ["a"], 1).image_size
    with pytest.raises(ValueError, match="32 pixels"):
        _ = rh.Model(brightest, ["a"], 1, size=64).image_size


@pytest.mark.parametrize(
    "wrong",
    [{"classes": []}, {"classes": ["a", "a"]}, {"resolution": 0}, {"std": [1, 0]}],
)
def test_model_arguments(wrong):
    with pytest.raises(ValueError):
        rh.Model(**({"path": "m.onnx", "classes": ["a"], "resolution": 1} | wrong))


def test_device_and_providers():
    with pytest.raises(ValueError, match="use device"):
        rh.Model("m.pt2", ["a"], 1, providers=["CPUExecutionProvider"])
    with pytest.raises(ValueError, match="use providers"):
        rh.Model("m.onnx", ["a"], 1, device="mps")


def test_integer_model(tmp_path, folder):
    put = TensorProto.UINT16, [1, 3, SIZE, SIZE]
    path = tmp_path / "raw.onnx"
    save(path, [helper.make_node("Identity", ["image"], ["out"])], put, put)
    series = rh.RasterSeries.from_folder(folder)
    area = (LEFT, TOP - 20, LEFT + 20, TOP)
    cover = series.segment(rh.Model(path, ["a", "b", "c"], 0.5), area, overlap=0)
    assert (cover["class"] == series.read(area).data.argmax(axis=0)).all()
    with pytest.raises(ValueError, match="cannot be used"):
        series.segment(rh.Model(path, ["a", "b", "c"], 0.5, std=2), area, overlap=0)
