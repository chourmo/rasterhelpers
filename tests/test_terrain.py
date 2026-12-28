import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import pytest
from conftest import CRS, ORIGIN, RESOLUTION, write_tiles

import rasterhelpers as rh
from rasterhelpers import _terrain
from rasterhelpers.sun import north

SIZE = 800  # pixels: 400 m
LEFT, TOP = ORIGIN


def make(folder, image, **options):
    """Series of a surface with a single band."""
    write_tiles(folder, image[None].astype("float32"), **options)
    return rh.RasterSeries.from_folder(folder, bands=["altitude"])


def points(*xy):
    """Points from distances in metres to the left and the top."""
    x, y = np.array(xy, dtype="float64").T
    return gpd.GeoSeries(gpd.points_from_xy(LEFT + x, TOP - y), crs=CRS)


def grid_azimuth(angle):
    """Geographic azimuth of a direction of the image."""
    return angle - north(pyproj.CRS(CRS), LEFT + 200, TOP - 200)[2]


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    return make(tmp_path_factory.mktemp("flat") / "t", np.full((SIZE, SIZE), 50.0))


@pytest.fixture(scope="module")
def wall(tmp_path_factory):
    """Flat ground at 50 m, and a wall of 20 m from 300 m to 310 m to the right."""
    image = np.full((SIZE, SIZE), 50.0)
    image[:, 600:620] = 70
    return make(tmp_path_factory.mktemp("wall") / "t", image)


# --- sun ----------------------------------------------------------------

# pvlib 0.16.2, spa_python(times, 43.29, 5.38): azimuth and true elevation
SUN = {
    "1975-01-15 09:00Z": (139.865, 14.878),
    "2026-03-20 06:30Z": (97.694, 7.890),
    "2026-06-21 11:41Z": (180.477, 70.147),
    "2026-06-21 18:00Z": (290.588, 12.445),
    "2026-12-21 08:00Z": (131.526, 6.817),
    "2026-12-21 23:00Z": (336.148, -68.748),
    "2045-09-10 15:00Z": (244.535, 30.665),
}


def test_sun_position():
    times = pd.DatetimeIndex(list(SUN)).tz_convert("Europe/Paris")
    sun = rh.sun_position(times, 5.38, 43.29)
    expected = np.array(list(SUN.values()))
    np.testing.assert_allclose(sun["azimuth"], expected[:, 0], atol=0.03)
    np.testing.assert_allclose(sun["elevation"], expected[:, 1], atol=0.02)
    assert sun.index.equals(times)


def test_sun_position_needs_a_time_zone():
    with pytest.raises(ValueError, match="time zone"):
        rh.sun_position(pd.date_range("2026-06-21", periods=2), 5, 43)


def test_north():
    """The north of a conic projection turns with the longitude."""
    crs = pyproj.CRS(2154)
    for longitude in (-2, 3, 5.4):
        x, y = pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform(
            longitude, 43.3
        )
        factors = pyproj.Proj(crs).get_factors(longitude, 43.3)
        lon, lat, angle = north(crs, x, y)
        assert (lon, lat) == pytest.approx((longitude, 43.3))
        assert abs(angle) == pytest.approx(abs(factors.meridian_convergence), abs=1e-3)
    # east of the central meridian, the north is on the left of the top
    assert angle < 0


# --- horizon ------------------------------------------------------------


def test_steps():
    distances, sizes = _terrain.steps(1000)
    assert distances[0] == _terrain.FIRST
    assert distances[-1] <= 1000 * (1 + _terrain.GROWTH)
    assert distances[-1] >= 1000 / (1 + _terrain.GROWTH)
    assert (np.diff(distances) > 0).all()
    # no gap larger than a step, at the change between the two parts too
    assert (np.diff(distances) <= sizes[1:] + 1e-9).all()
    assert _terrain.steps(10)[0].tolist() == [1.5 + i for i in range(9)]


def test_flat(flat):
    here = points((200, 200), (150, 210))
    angles = flat.horizon(here, [0, 90, 200], distance=100)
    assert angles.columns.tolist() == [0, 90, 200]
    assert angles.index.equals(here.index)
    np.testing.assert_allclose(angles.astype("float64"), 0, atol=1e-5)
    assert flat.sky_view(here, distance=100).tolist() == [1, 1]


@pytest.mark.parametrize("away", [5, 20, 80, 150])
def test_horizon_of_a_wall(wall, away):
    here = points((300 - away, 200.2))
    toward, back = grid_azimuth(90), grid_azimuth(270)
    angles = wall.horizon(here, [toward, back], distance=180).iloc[0]
    expected = np.degrees(np.arctan(20 / away))
    # the wall is met at the first step after it
    assert expected * 0.93 - 0.5 <= angles[toward] <= expected * 1.06
    assert angles[back] == pytest.approx(0, abs=1e-5)


@pytest.mark.parametrize("away, width", [(5, 1), (75, 8), (150, 16)])
def test_horizon_does_not_miss_a_building(tmp_path, away, width):
    """One pixel up to 10 m, then 5 % of the distance."""
    image = np.zeros((SIZE, SIZE))
    image[:, 701 : 701 + width] = 30
    series = make(tmp_path / "t", image)
    here = points(*[(350 - away - i * 0.25, 200) for i in range(20)])
    angles = series.horizon(here, [grid_azimuth(90)], distance=180).iloc[:, 0]
    assert (angles > np.degrees(np.arctan(30 / (away + 5) / 1.12))).all()


def test_height_and_distance(wall):
    here, toward = points((280, 200)), grid_azimuth(90)
    high = wall.horizon(here, [toward], height=20).iloc[0, 0]
    assert high == pytest.approx(0, abs=0.01)
    assert wall.horizon(here, [toward], height=30).iloc[0, 0] < 0
    near = wall.horizon(here, [toward], distance=15).iloc[0, 0]
    assert near == pytest.approx(0, abs=1e-5)


def test_ground(tmp_path, wall):
    """Under the wall, the point is on the ground and does not see the sky."""
    ground = make(tmp_path / "g", np.full((SIZE, SIZE), 50.0))
    here = points((305, 200), (280, 200))
    roof = wall.horizon(here, [grid_azimuth(0)])
    np.testing.assert_allclose(roof.iloc[:, 0], 0, atol=1e-5)
    under = wall.horizon(here, [grid_azimuth(0)], ground=ground)
    assert under.iloc[:, 0].tolist() == pytest.approx([90, 0], abs=1e-5)
    sky = wall.sky_view(here, ground=ground)
    assert sky.iloc[0] == pytest.approx(0, abs=1e-6)
    assert 0.5 < sky.iloc[1] < 1
    noon = pd.DatetimeIndex(["2026-06-21 13:40"], tz="Europe/Paris")
    assert wall.sunlight(here, noon, ground=ground).iloc[:, 0].tolist() == [False, True]


def test_sky_view_of_a_long_street(tmp_path):
    """Middle of a street of 10 m between buildings of 10 m: cos(atan(2))."""
    image = np.full((SIZE, SIZE), 10.0)
    image[:, 390:410] = 0
    series = make(tmp_path / "t", image)
    sky = series.sky_view(points((200, 200)), distance=190, directions=72)
    assert sky.dtype == "float[pyarrow]"
    assert sky.iloc[0] == pytest.approx(np.cos(np.arctan(2)), abs=0.03)


# --- sunlight -----------------------------------------------------------


def test_sunlight(wall):
    """West of a wall: in the shade in the morning, up to its height over the
    tangent of the sun."""
    times = pd.date_range("2026-03-20 03:00", periods=20, freq="h", tz="Europe/Paris")
    here = points((290, 200), (100, 200))
    light = wall.sunlight(here, times, distance=190)
    assert light.columns.equals(times)
    assert (light.dtypes == "bool[pyarrow]").all()
    sun = rh.sun_position(times, 5.38, 43.3)
    night = (sun["elevation"] <= 0).to_numpy(bool)
    assert not light.loc[:, night].any(axis=None)
    morning = pd.Timestamp("2026-03-20 08:00", tz="Europe/Paris")
    evening = pd.Timestamp("2026-03-20 17:00", tz="Europe/Paris")
    assert light[morning].tolist() == [False, True]
    assert light[evening].all()


def test_length_of_a_shadow(wall):
    time = pd.DatetimeIndex(["2026-03-20 09:30"], tz="Europe/Paris")
    sun = rh.sun_position(time, *north(pyproj.CRS(CRS), LEFT + 250, TOP - 200)[:2])
    azimuth, elevation = np.radians(sun.iloc[0].to_numpy("float64"))
    turn = np.radians(grid_azimuth(0))
    expected = 20 / np.tan(elevation) * np.sin(azimuth - turn)
    away = np.arange(1, 60, 0.5)
    light = wall.sunlight(points(*[(300 - a, 200) for a in away]), time).iloc[:, 0]
    shade = away[~light.to_numpy(bool)]
    assert shade.max() == pytest.approx(expected, abs=max(1.0, expected * 0.06))
    assert (np.diff(shade) == 0.5).all()


# --- missing data and arguments -----------------------------------------


def test_missing(tmp_path, wall, caplog):
    series = make(tmp_path / "t", np.zeros((400, 600)), missing={(2, 1)})
    here = points((50, 50), (250, 150), (-500, 0))
    here = pd.concat([here, gpd.GeoSeries([None], crs=CRS)], ignore_index=True)
    with caplog.at_level("INFO", logger="rasterhelpers"):
        sky = series.sky_view(here, distance=20)
    assert sky.isna().tolist() == [False, True, True, True]
    assert "3 without altitude" in caplog.text
    time = pd.DatetimeIndex(["2026-06-21 13:00"], tz="Europe/Paris")
    light = series.sunlight(here, time, distance=20).iloc[:, 0]
    assert light.isna().tolist() == [False, True, True, True]
    # a direction out of the tiles is not known
    edge = points((0.25, 50))
    west = series.horizon(edge, [grid_azimuth(270), grid_azimuth(90)], distance=20)
    assert west.isna().iloc[0].tolist() == [True, False]


def test_surroundings_out_of_the_tiles_are_counted(flat, caplog):
    with caplog.at_level("INFO", logger="rasterhelpers"):
        flat.sky_view(points((200, 200), (380, 200)), distance=100)
    assert "1 with a part of the surroundings out" in caplog.text


def test_no_points(flat):
    empty = points((1, 1)).iloc[:0]
    times = pd.date_range("2026-06-21", periods=3, freq="h", tz="UTC")
    assert flat.sky_view(empty).empty
    assert flat.horizon(empty, [0, 90]).shape == (0, 2)
    assert flat.sunlight(empty, times).shape == (0, 3)
    away = points((-900, 0))
    assert flat.horizon(away, [0, 90]).isna().all(axis=None)
    assert flat.sunlight(away, times).isna().all(axis=None)


def test_groups_and_threads_give_the_same(wall):
    rng = np.random.default_rng(1)
    here = points(*rng.uniform(5, 395, (300, 2)))
    here.index = rng.permutation(300)
    one = wall.sky_view(here, distance=30, workers=1)
    pd.testing.assert_series_equal(one, wall.sky_view(here, distance=30))
    alone = wall.sky_view(here.iloc[[7]], distance=30)
    assert alone.iloc[0] == pytest.approx(one.iloc[7], abs=1e-6)
    other = wall.sky_view(here.to_crs(4326), distance=30)
    np.testing.assert_allclose(other, one, atol=0.05)


def test_image_of_points(wall):
    bounds = (LEFT + 250, TOP - 220, LEFT + 299, TOP - 200)
    image = wall.read(bounds, factor=2)
    pixels = image.to_geodataframe()
    sky = wall.sky_view(pixels, distance=60)
    table = pixels.get_coordinates().assign(sky=sky)
    made = rh.Raster.from_frame(table, pixels.crs, image.resolution)
    assert made.data.shape == image.data.shape and made.origin == image.origin
    # darker and darker near the wall
    assert (np.diff(made.data[0], axis=1) < 0.01).all()
    assert made.data[0][:, -1].max() < made.data[0][:, 0].min()


def test_arguments(flat, series):
    here = points((100, 100))
    with pytest.raises(ValueError, match="single band"):
        series.sky_view(here)
    with pytest.raises(ValueError, match="single band"):
        flat.sky_view(here, ground=series)
    with pytest.raises(ValueError, match="distance"):
        flat.sky_view(here, distance=0)
    with pytest.raises(ValueError, match="too long"):
        flat.sky_view(here, distance=5000)
    with pytest.raises(ValueError, match="directions"):
        flat.sky_view(here, directions=2)
    with pytest.raises(ValueError, match="azimuths"):
        flat.horizon(here, [np.nan])
    with pytest.raises(ValueError, match="time zone"):
        flat.sunlight(here, pd.DatetimeIndex(["2026-06-21"]))
    assert RESOLUTION == flat.grid.resolution
