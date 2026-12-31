"""Polygons written as tiles."""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin

import rasterhelpers as rh
from rasterhelpers import _vector

LEFT, TOP, SIDE = 890000.0, 6250000.0, 100.0
AREA = (LEFT + 10, TOP - 190, LEFT + 190, TOP - 10)
OPTIONS = {"resolution": 0.5, "tile_size": 200}


def cells(left, top, seed):
    """Squares and circles of 100 m by 200 m, over a background with a hole"""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(left, left + 100, 40), rng.uniform(top - 200, top, 40)
    shapes = shapely.buffer(shapely.points(x, y), rng.uniform(1, 12, 40))
    box = shapely.box(left, top - 200, left + 100, top)
    hole = shapely.box(left + 40, top - 60, left + 50, top - 40)
    shapes = np.r_[box.difference(hole), shapely.intersection(shapes, box)]
    frame = {"numero": np.r_[3, rng.integers(0, 12, 40)], "classe": "x"}
    return gpd.GeoDataFrame(frame, geometry=shapes, crs=2154)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("vector")
    for i in range(2):
        cells(LEFT + 100 * i, TOP, i).to_file(folder / f"part_{i}.gpkg")
    return folder


def expected(files):
    frames = [gpd.read_file(x) for x in sorted(files.glob("*.gpkg"))]
    shapes = [z for f in frames for z in zip(f.geometry, f["numero"], strict=True)]
    transform = from_origin(LEFT, TOP, 0.5, 0.5)
    return rasterize(shapes, (400, 400), 255, transform=transform, dtype="uint8")


@pytest.mark.parametrize("large, square", [(5000, 500), (3, 70)])
def test_rasterize(files, tmp_path, monkeypatch, large, square):
    # also with every polygon cut in squares
    monkeypatch.setattr(_vector, "_LARGE", large)
    monkeypatch.setattr(_vector, "_SQUARE", square)
    cover = rh.rasterize_to_folder(
        files, tmp_path / "a" / "b", "numero", AREA, **OPTIONS
    )
    assert len(cover) == 4 and cover.bands == ["class"] and cover.nodata == 255
    image = cover.read((LEFT, TOP - 200, LEFT + 200, TOP))
    codes = np.where(image.valid, image["class"], 255)
    assert (codes == expected(files)).mean() > 0.9999
    # a part of the hole has no code
    assert (~image.valid).sum() == (expected(files) == 255).sum() > 50
    assert not list((tmp_path / "a" / "b").glob("*.part"))


def test_rasterize_invalid(tmp_path, monkeypatch):
    # an outline that crosses itself, cut in squares
    monkeypatch.setattr(_vector, "_LARGE", 3)
    monkeypatch.setattr(_vector, "_SQUARE", 70)
    bow = shapely.Polygon([(0, 0), (90, 90), (90, 0), (0, 90)])
    bow = shapely.transform(bow, lambda xy: xy + [LEFT + 5, TOP - 95])
    assert not bow.is_valid
    frame = gpd.GeoDataFrame({"numero": [4]}, geometry=[bow], crs=2154)
    frame.to_file(tmp_path / "bow.gpkg")
    area = (LEFT + 10, TOP - 90, LEFT + 90, TOP - 10)
    cover = rh.rasterize_to_folder(
        tmp_path / "bow.gpkg", tmp_path / "t", "numero", area, **OPTIONS
    )
    image = cover.read((LEFT, TOP - 100, LEFT + 100, TOP))
    assert image.valid.mean() == pytest.approx(0.405, abs=0.003)
    assert (image["class"][image.valid] == 4).all()


def test_rasterize_goes_on(files, tmp_path):
    first = sorted(files.glob("*.gpkg"))[:1]
    small = shapely.box(LEFT + 10, TOP - 90, LEFT + 90, TOP - 10)
    assert len(rh.rasterize_to_folder(first, tmp_path, "numero", small, **OPTIONS)) == 1
    path = next(tmp_path.glob("*.tif"))
    before = path.stat().st_mtime_ns
    # a larger area, and one more file beside
    cover = rh.rasterize_to_folder(files, tmp_path, "numero", AREA, **OPTIONS)
    assert len(cover) == 4 and path.stat().st_mtime_ns == before
    kept = json.loads((tmp_path / "_rasterize.json").read_text(encoding="utf-8"))
    assert sorted(kept["files"]) == ["part_0.gpkg", "part_1.gpkg"]


@pytest.fixture(scope="module")
def parquet(files, tmp_path_factory):
    """The same polygons in one file, in the folders of a catalog"""
    path = tmp_path_factory.mktemp("parquet") / "zone=D013" / "numero=9" / "a.parquet"
    path.parent.mkdir(parents=True)
    frames = [gpd.read_file(x) for x in sorted(files.glob("*.gpkg"))]
    frame = pd.concat(frames, ignore_index=True).rename_geometry("shape")
    frame.to_parquet(path, write_covering_bbox=True, row_group_size=10)
    return path


def test_rasterize_parquet(files, parquet, tmp_path):
    for source in (parquet, parquet.parent):
        folder = tmp_path / source.name
        cover = rh.rasterize_to_folder(source, folder, "numero", AREA, **OPTIONS)
        image = cover.read((LEFT, TOP - 200, LEFT + 200, TOP))
        codes = np.where(image.valid, image["class"], 255)
        assert (codes == expected(files)).mean() > 0.9999
    # the usual name of the geometry
    frame = gpd.read_parquet(parquet, partitioning=None).rename_geometry("geometry")
    frame.to_parquet(tmp_path / "usual.parquet", write_covering_bbox=True)
    usual = rh.rasterize_to_folder(
        tmp_path / "usual.parquet", tmp_path / "u", "numero", AREA, **OPTIONS
    )
    again = usual.read((LEFT, TOP - 200, LEFT + 200, TOP))
    assert (again.data == image.data).all()
    # beside a GeoPackage
    both = [parquet, *files.glob("*.gpkg")]
    assert len(rh.rasterize_to_folder(both, tmp_path / "b", "numero", AREA)) == 1


def test_rasterize_parquet_errors(parquet, tmp_path):
    frame = gpd.read_parquet(parquet, partitioning=None)
    path = tmp_path / "a.parquet"

    def call(**options):
        rh.rasterize_to_folder(path, tmp_path / "t", "numero", AREA, **options)

    frame.to_parquet(path)
    with pytest.raises(ValueError, match="no bbox column"):
        call()
    pd.DataFrame(frame[["numero"]]).to_parquet(path)
    with pytest.raises(ValueError, match="not a GeoParquet"):
        call()
    frame.to_crs(4326).to_parquet(path, write_covering_bbox=True)
    with pytest.raises(ValueError, match="not a projected"):
        call()
    frame.set_crs(None, allow_override=True).to_parquet(path, write_covering_bbox=True)
    with pytest.raises(ValueError, match="same CRS"):
        call()
    frame.iloc[:0].to_parquet(path, write_covering_bbox=True)
    with pytest.raises(ValueError, match="no file covers"):
        call()
    with pytest.raises(ValueError, match="no layers"):
        call(layer="a")


def test_rasterize_another_edition(files, tmp_path):
    rh.rasterize_to_folder(files, tmp_path / "t", "numero", AREA, **OPTIONS)
    other = tmp_path / "other.gpkg"
    cells(LEFT, TOP, 5).to_file(other)
    with pytest.raises(ValueError, match="made without other.gpkg"):
        rh.rasterize_to_folder(other, tmp_path / "t", "numero", AREA, **OPTIONS)
    with pytest.raises(ValueError, match="another call .resolution."):
        rh.rasterize_to_folder(
            files, tmp_path / "t", "numero", AREA, resolution=1, tile_size=200
        )


def test_rasterize_errors(files, tmp_path):
    far = (0, 0, 10, 10)
    with pytest.raises(ValueError, match="no file covers"):
        rh.rasterize_to_folder(files, tmp_path / "t", "numero", far)
    with pytest.raises(FileNotFoundError):
        rh.rasterize_to_folder(tmp_path, tmp_path / "t", "numero", AREA)
    large = cells(LEFT, TOP, 1).assign(numero=300)
    large.to_file(tmp_path / "large.gpkg")
    with pytest.raises(ValueError, match="from 0 to 254"):
        rh.rasterize_to_folder(
            tmp_path / "large.gpkg", tmp_path / "t", "numero", AREA, **OPTIONS
        )
