"""Images and statistics of many polygons, compared with those of each one."""

import logging
import multiprocessing
import threading
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from conftest import ORIGIN, RESOLUTION, write_tiles

import rasterhelpers as rh
from rasterhelpers import _plan, _reader

X, Y = ORIGIN
FUNCTIONS = ["count", "sum", "mean", "std", "min", "median", "max"]


@pytest.fixture
def streets():
    """Bands along 60 lines, some past the tiles, in a random order."""
    rng = np.random.default_rng(5)
    start = rng.uniform((-10, -210), (310, 10), (60, 2))
    angle, length = rng.uniform(0, 6.3, 60), rng.uniform(2, 60, 60)
    end = start + np.c_[np.cos(angle), np.sin(angle)] * length[:, None]
    lines = shapely.linestrings(np.stack([start, end], axis=1) + [X, Y])
    index = pd.Index([f"street {i}" for i in rng.permutation(60)], name="id")
    return gpd.GeoSeries(
        shapely.buffer(lines, 4, cap_style="flat"), index=index, crs="EPSG:2154"
    )


@pytest.fixture
def blocks_read(monkeypatch):
    read, original = [], _reader._fetch

    async def fetch(file, xy):
        read.extend((file.path, *block) for block in xy)
        return await original(file, xy)

    monkeypatch.setattr(_reader, "_fetch", fetch)
    return read


def total(image):
    return {"count": int(image.valid.sum()), "red": image["red"][image.valid].sum()}


# --- groups -------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [{}, {"margin": 3}, {"factor": 4}, {"bands": ["blue"], "margin": 1, "factor": 2}],
)
def test_images_are_those_of_read(series, streets, options):
    groups = series.groups(streets, group_bytes=300_000, **options)
    assert len(groups) > 3
    seen = []
    for group in groups:
        assert len(group) == len(group.labels)
        for label, piece, image in group:
            assert piece == 0
            assert image.equals(series.read(streets[label], **options))
            seen.append(label)
    assert sorted(seen) == sorted(streets.index)


def test_blocks_are_read_once_by_group(series, streets, blocks_read):
    groups = series.groups(streets, group_bytes=10**9)
    assert len(groups) == 1 and not blocks_read
    assert sum(1 for _ in groups[0]) == 60
    assert len(blocks_read) == len(set(blocks_read))
    one = len(blocks_read)
    blocks_read.clear()
    for group in series.groups(streets, group_bytes=600_000):
        before = len(blocks_read)
        list(group)
        some = blocks_read[before:]
        assert len(some) == len(set(some))
        # 3 bands of uint16 and the mask
        assert len(some) * 64 * 64 * 7 <= 600_000 or len(group) == 1
    several = len(blocks_read)
    blocks_read.clear()
    for street in streets:
        series.read(street)
    assert one < several < len(blocks_read)


def test_group_repr_and_bounds(series, streets):
    group = series.groups(streets.iloc[:1])[0]
    image = series.read(streets.iloc[0])
    assert group.bounds == pytest.approx(image.bounds)
    assert repr(group).startswith("Group(1 images, bounds=")


def test_bisect_shares_every_item():
    rng = np.random.default_rng(0)
    centers = rng.random((500, 2))
    # 20 items at the same place cannot be separated by their position
    centers[:20] = 0.5
    item = np.repeat(np.arange(500), 3)
    block = rng.integers(0, 400, 1500)
    zeros = np.zeros(1500, dtype="int64")
    blocks = _plan.Blocks(item, zeros, block, zeros, np.full(1500, 10))
    groups = _plan.bisect(centers, blocks, 200)
    assert sorted(np.concatenate(groups).tolist()) == list(range(500))
    for items in groups:
        assert len(set(block[np.isin(item, items)])) <= 20


# --- long polygons ------------------------------------------------------


@pytest.mark.parametrize("factor", [1, 4])
def test_pieces_have_each_pixel_once(series, factor):
    ring = shapely.Point(X + 100, Y - 100).buffer(90).exterior.buffer(3)
    polygons = gpd.GeoSeries([ring], crs="EPSG:2154")
    whole = series.read(ring, factor=factor).to_frame()
    pieces = [
        image
        for group in series.groups(polygons, max_pixels=10_000, factor=factor)
        for _, _, image in group
    ]
    assert len(pieces) > 10
    assert max(image.valid.size for image in pieces) <= 10_000 / factor**2
    found = pd.concat([image.to_frame() for image in pieces])
    key = ["y", "x"]
    found, whole = (
        f.assign(x=f["x"].round(3), y=f["y"].round(3))
        .sort_values(key)
        .reset_index(drop=True)
        for f in (found, whole)
    )
    pd.testing.assert_frame_equal(found, whole)


def test_pieces_have_a_margin(series):
    street = shapely.box(X + 10, Y - 60, X + 290, Y - 50)
    polygons = gpd.GeoSeries([street], crs="EPSG:2154")
    images = [
        image
        for group in series.groups(polygons, margin=5, max_pixels=10_000)
        for *_, image in group
    ]
    assert len(images) == 6
    # 50 m, and 5 m on each side: the pixels of the margin are read, not valid
    assert {image.shape for image in images} == {(40, 120), (40, 80)}
    assert sum(image.valid.sum() for image in images) == street.area / RESOLUTION**2
    assert all(image.data.all() for image in images)


def test_polygon_much_larger_than_the_tiles(series):
    huge = gpd.GeoSeries([shapely.Point(X, Y).buffer(1e6)], crs="EPSG:2154")
    result = series.map(huge, total, max_pixels=10_000)
    assert result["count"].sum() == 5 * 200 * 200
    # and not on the tiles at all
    far = gpd.GeoSeries([shapely.box(0, 0, 1e6, 1e6)], crs="EPSG:2154")
    assert series.map(far, total)["piece"].tolist() == [0]


# --- map ----------------------------------------------------------------


@pytest.mark.parametrize("workers", [1, 4])
def test_map(series, streets, workers):
    result = series.map(streets, total, group_bytes=300_000, workers=workers)
    assert result.index.equals(streets.index)
    assert list(result) == ["piece", "count", "red"]
    for label, row in result.iterrows():
        image = series.read(streets[label])
        if image.valid.any():
            assert row["count"] == image.valid.sum()
            assert row["red"] == image["red"][image.valid].sum()
        else:
            assert row[["count", "red"]].isna().all()
    assert str(result["count"].dtype) == "int64[pyarrow]"


def test_map_uses_several_threads(series, streets):
    names = set()
    barrier = threading.Barrier(2, timeout=20)

    def wait(image):
        if threading.current_thread().name not in names:
            names.add(threading.current_thread().name)
            if len(names) <= 2:
                barrier.wait()
        return 1

    series.map(streets, wait, group_bytes=300_000, workers=2)
    assert len(names) == 2


def test_map_in_processes(series, streets):
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(2, mp_context=context) as executor:
        found = series.map(streets, total, group_bytes=300_000, executor=executor)
    pd.testing.assert_frame_equal(found, series.map(streets, total))


def test_map_missing_polygons_and_pieces(series):
    polygons = gpd.GeoDataFrame(
        geometry=[
            shapely.box(X + 10, Y - 30, X + 290, Y - 10),
            None,
            shapely.Polygon(),
            shapely.box(0, 0, 1, 1),
            shapely.box(X + 1, Y - 3, X + 3, Y - 1),
        ],
        # the labels are not unique
        index=["a", "b", "c", "a", "b"],
        crs="EPSG:2154",
    ).to_crs("EPSG:4326")
    result = series.map(polygons, total, max_pixels=10_000)
    pieces = (result.index == "a").sum() - 1
    assert result.index.tolist() == ["a"] * pieces + ["b", "c", "a", "b"]
    assert result["piece"].tolist() == [*range(pieces), 0, 0, 0, 0]
    assert result["count"].isna().tolist() == [False] * pieces + [True] * 3 + [False]


@pytest.mark.parametrize(
    "function, dtype, first",
    [
        (lambda image: 1.5, "double[pyarrow]", 1.5),
        (lambda image: np.float32(1.5), "float[pyarrow]", 1.5),
        (lambda image: "a", "string[pyarrow]", "a"),
        (lambda image: shapely.Point(1, 2), "object", shapely.Point(1, 2)),
        (lambda image: {"value": [1, 2]}, "list<item: int64>[pyarrow]", [1, 2]),
    ],
)
def test_map_types(series, function, dtype, first):
    polygons = gpd.GeoSeries([shapely.box(X, Y - 5, X + 5, Y), None], crs="EPSG:2154")
    result = series.map(polygons, function)
    assert str(result["value"].dtype) == dtype
    value = result["value"].iloc[0]
    assert (list(value) if isinstance(first, list) else value) == first
    assert pd.isna(result["value"].iloc[1])


def test_map_error_names_the_polygon(series, streets):
    def fail(image):
        raise ZeroDivisionError("oops")

    with pytest.raises(ZeroDivisionError, match="oops") as error:
        series.map(streets, fail)
    assert "for the polygon 'street" in error.value.__notes__[0]


def test_map_arguments(series, streets):
    empty = series.map(streets.iloc[:0], total)
    assert empty.shape == (0, 1)
    with pytest.raises(ValueError, match="workers"):
        series.map(streets, total, workers=0)
    with pytest.raises(ValueError, match="too small"):
        series.groups(streets, max_pixels=0)
    with pytest.raises(ValueError, match="factor"):
        series.groups(streets, factor=1.5)
    with pytest.raises(ValueError, match="must be polygons"):
        series.map(streets.boundary, total)
    with pytest.raises(ValueError, match="no CRS"):
        series.map(streets.set_crs(None, allow_override=True), total)
    with pytest.raises(ValueError, match="named piece"):
        series.map(streets, lambda image: {"piece": 1})


def test_log(series, streets, caplog):
    with caplog.at_level(logging.INFO, logger="rasterhelpers"):
        series.map(streets, total)
    assert "60 polygons, 60 images" in caplog.text


# --- zonal --------------------------------------------------------------


@pytest.mark.parametrize("workers", [1, 3])
def test_zonal_is_the_same_as_on_the_image(series, streets, workers):
    polygons = pd.concat(
        [
            streets,
            gpd.GeoSeries(
                [None, shapely.box(X - 50, Y - 180, X + 400, Y + 10)],
                index=["none", "large"],
                crs="EPSG:2154",
            ),
        ]
    )
    found = series.zonal(polygons, FUNCTIONS, group_bytes=300_000, workers=workers)
    expected = series.read(series.bounds).zonal(polygons, FUNCTIONS)
    pd.testing.assert_frame_equal(found, expected, rtol=1e-9)
    assert found.index.equals(polygons.index)


def test_zonal_floats_far_from_zero(tmp_path):
    data = 1e6 + np.random.default_rng(1).random((2, 400, 400), dtype="float32")
    data = data.astype("float32")
    data[0, :150] = np.nan
    data[:, :30] = np.nan
    write_tiles(tmp_path / "t", data, nodata=float("nan"))
    series = rh.RasterSeries.from_folder(tmp_path / "t")
    polygons = gpd.GeoSeries(
        [shapely.box(X, Y - 200, X + 200, Y), shapely.box(X, Y - 10, X + 9, Y)],
        crs="EPSG:2154",
    )
    found = series.zonal(polygons, FUNCTIONS)
    values = data[0][~np.isnan(data[0])].astype("float64")
    assert found["band_1_std"].iloc[0] == pytest.approx(values.std(), rel=1e-9)
    pd.testing.assert_frame_equal(
        found, series.read(series.bounds).zonal(polygons, FUNCTIONS), rtol=1e-9
    )
    assert found["band_2_count"].iloc[1] == 0


def test_zonal_reads_only_the_blocks_of_the_polygon(series, blocks_read):
    line = shapely.LineString([(X + 5, Y - 5), (X + 95, Y - 95)])
    polygons = gpd.GeoSeries([line.buffer(1)], crs="EPSG:2154")
    series.zonal(polygons, "mean", bands=["green"])
    # 16 blocks in the bounds
    assert len(blocks_read) == len(set(blocks_read)) <= 10


def test_zonal_arguments(series, streets):
    assert series.zonal(streets.iloc[:0]).shape == (0, 18)
    assert list(series.zonal(streets, "mean", bands="red")) == ["red_mean"]
    with pytest.raises(ValueError, match="no functions"):
        series.zonal(streets, "mode")
