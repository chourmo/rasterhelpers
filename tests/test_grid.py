import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import pytest
import shapely

from rasterhelpers import Grid


@pytest.fixture
def grid():
    return Grid("EPSG:2154", (890000, 6250000), 0.5, 200)


def points(x, y, crs="EPSG:2154", **kwargs):
    return gpd.GeoSeries(gpd.points_from_xy(x, y), crs=crs, **kwargs)


def pairs(tiles):
    return list(tiles.itertuples(index=False, name=None))


def test_locate_corners_and_negative_tiles(grid):
    x = [890000, 890099.9, 890100, 889999.9]
    y = [6250000, 6249900.1, 6249900, 6250000.1]
    located = grid.locate(points(x, y, index=list("abcd")))
    assert list(located.index) == list("abcd")
    assert located["tile_x"].tolist() == [0, 0, 1, -1]
    assert located["tile_y"].tolist() == [0, 0, 1, -1]
    assert located["col"].tolist() == [0, 199, 0, 199]
    assert located["row"].tolist() == [0, 199, 0, 199]


def test_locate_is_exact_on_pixel_edges():
    # x / 0.05 is just below an integer for some of these
    grid = Grid("EPSG:3944", (0, 0), 0.05, 100_000)
    n = np.arange(1, 5000)
    located = grid.locate(points(n * 0.05, -n * 0.05, crs="EPSG:3944"))
    assert located["col"].tolist() == n.tolist()
    assert located["row"].tolist() == n.tolist()


def test_locate_reprojects(grid):
    inside = points([890050.25], [6249950.25])
    pd.testing.assert_frame_equal(
        grid.locate(inside), grid.locate(inside.to_crs("EPSG:4326"))
    )


def test_locate_missing_points(grid):
    located = grid.locate(
        gpd.GeoSeries(
            [None, shapely.Point(), shapely.Point(890001, 6249999)], crs="EPSG:2154"
        )
    )
    assert located["col"].isna().tolist() == [True, True, False]
    assert located["col"].dtype == "int64[pyarrow]"


def test_locate_errors(grid):
    with pytest.raises(ValueError, match="no CRS"):
        grid.locate(points([0], [0], crs=None))
    with pytest.raises(ValueError, match="must be points"):
        grid.locate(gpd.GeoSeries([shapely.box(0, 0, 1, 1)], crs="EPSG:2154"))
    with pytest.raises(TypeError):
        grid.locate([shapely.Point(0, 0)])


def test_tiles_of_bounds(grid):
    # the bounds end on the edge of a tile: the next one is not covered
    assert pairs(grid.tiles((890000, 6249900, 890100, 6250000))) == [(0, 0)]
    bounds = (890050, 6249850, 890150, 6249950)
    assert pairs(grid.tiles(bounds)) == [(0, 0), (1, 0), (0, 1), (1, 1)]


def test_tiles_with_a_margin(grid):
    bounds = (890010, 6249910, 890090, 6249990)
    assert pairs(grid.tiles(bounds, margin=10)) == [(0, 0)]
    assert len(grid.tiles(bounds, margin=11)) == 9


def test_tiles_leaves_out_those_far_from_the_geometry(grid):
    # it goes through 5 of the 9 tiles of its bounds
    expected = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)]
    line = shapely.LineString([(890010, 6249990), (890290, 6249715)])
    assert pairs(grid.tiles(line)) == expected
    area = gpd.GeoSeries([line], crs="EPSG:2154").to_crs("EPSG:4326")
    assert pairs(grid.tiles(area)) == expected


def test_tiles_errors(grid):
    with pytest.raises(ValueError, match="xmin"):
        grid.tiles((10, 0, 0, 10))
    with pytest.raises(ValueError, match="empty"):
        grid.tiles(shapely.Polygon())
    with pytest.raises(ValueError, match="margin"):
        grid.tiles((0, 0, 1, 1), margin=-1)
    with pytest.raises(ValueError, match="finite"):
        grid.tiles((0, 0, float("nan"), 1))


def test_equality_hash_and_repr(grid):
    same = Grid(pyproj.CRS(2154), (890000.0, 6250000.0), 0.5, 200)
    assert grid == same and hash(grid) == hash(same)
    assert grid != Grid("EPSG:2154", (890000, 6250000), 0.25, 200)
    assert repr(grid) == (
        "Grid('EPSG:2154', origin=(890000.0, 6250000.0), resolution=0.5, tile_size=200)"
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ((0, 0), 0, 200),
        ((0, 0), -1, 200),
        ((0, 0), 1, 0),
        ((0, 0), 1, 1.5),
        ((0, float("inf")), 1, 200),
    ],
)
def test_wrong_arguments(arguments):
    with pytest.raises(ValueError):
        Grid("EPSG:2154", *arguments)
