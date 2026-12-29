"""The .pt2 models, with the PyTorch environment only: pixi run -e torch test"""

import pickle
import threading

import numpy as np
import pytest
from conftest import ORIGIN, RESOLUTION

import rasterhelpers as rh
from rasterhelpers._engine import TorchEngine

torch = pytest.importorskip("torch")

LEFT, TOP = ORIGIN
SIZE = 32
AREA = (LEFT + 11, TOP - 170, LEFT + 260, TOP - 7)


class Brightest(torch.nn.Module):
    """The scores are the bands, computed on the pixels as floats."""

    def forward(self, image):
        return image.float() * 2


def save(path, count=None, size=SIZE, dtype=torch.float32, module=None):
    """Write a model for count images, any number of them by default."""
    put = torch.zeros((count or 2, 3, size, size), dtype=dtype)
    free = None if count else ({0: torch.export.Dim("batch", min=1, max=64)},)
    module = (module or Brightest()).eval()
    torch.export.save(torch.export.export(module, (put,), dynamic_shapes=free), path)
    return path


@pytest.fixture(scope="module", params=[1, None], ids=["one", "any"])
def model(request, tmp_path_factory):
    path = save(tmp_path_factory.mktemp("torch") / "brightest.pt2", request.param)
    return rh.Model(path, ["a", "b", "c"], RESOLUTION, device="cpu")


def test_segment(series, model):
    image = series.read(AREA)
    cover = series.segment(model, AREA, overlap=8)
    assert model.image_size == SIZE
    assert (cover.valid == image.valid).all()
    expected = image.data.argmax(axis=0)
    assert (cover["class"] == expected)[image.valid].all()
    # the images computed together do not change the result
    for workers in (1, 12):
        assert cover.equals(series.segment(model, AREA, overlap=8, workers=workers))


def test_mean_std_and_bands(series, model):
    area = (LEFT + 10, TOP - 40, LEFT + 50, TOP - 10)
    image = series.read(area)
    mean, std = [0, 30_000, 10_000], [1, 2, 0.5]
    scaled = rh.Model(model.path, ["a", "b", "c"], RESOLUTION, mean, std, device="cpu")
    scores = (image.data - np.reshape(mean, (3, 1, 1))) / np.reshape(std, (3, 1, 1))
    cover = series.segment(scaled, area, overlap=8)
    assert (cover["class"] == scores.astype("float32").argmax(axis=0)).all()
    with pytest.raises(ValueError, match="needs 3 bands"):
        series.segment(model, area, bands=["red"], overlap=8)


def test_the_default_device(series, model):
    # the graphics card when there is one
    chosen = rh.Model(model.path, ["a", "b", "c"], RESOLUTION)
    area = (LEFT, TOP - 40, LEFT + 50, TOP)
    cover = series.segment(chosen, area, overlap=8)
    assert chosen._engine.device in ("cuda", "mps", "cpu")
    assert cover.equals(series.segment(model, area, overlap=8))


def test_waiting_images_are_computed_together(tmp_path):
    engine = TorchEngine(str(save(tmp_path / "m.pt2")), "cpu")
    module, sizes = engine.session, []

    def count(put):
        sizes.append(len(put))
        return module(put)

    engine.session = count
    images = [np.full((3, SIZE, SIZE), i, dtype="float32") for i in range(20)]
    results = {}
    threads = [
        threading.Thread(target=lambda i=i: results.update({i: engine.run(images[i])}))
        for i in range(20)
    ]
    with engine._lock:
        for thread in threads:
            thread.start()
        while len(engine._waiting) < 20:
            pass
    for thread in threads:
        thread.join()
    assert sorted(sizes) == [4, 8, 8]
    assert all((results[i] == 2 * i).all() for i in range(20))


def test_an_error_reaches_every_thread(tmp_path, series):
    engine = TorchEngine(str(save(tmp_path / "m.pt2")), "cpu")
    with pytest.raises(Exception, match="."):
        engine.run(np.zeros((3, SIZE + 1, SIZE), dtype="float32"))
    # and the next image is computed
    assert engine.run(np.ones((3, SIZE, SIZE), dtype="float32")).max() == 2


def test_integer_model(tmp_path, series):
    path = save(tmp_path / "raw.pt2", dtype=torch.uint8)
    model = rh.Model(path, ["a", "b", "c"], RESOLUTION, device="cpu")
    assert model._engine.dtype == "uint8"
    scaled = rh.Model(path, ["a", "b", "c"], RESOLUTION, std=2, device="cpu")
    with pytest.raises(ValueError, match="cannot be used"):
        series.segment(scaled, (LEFT, TOP - 20, LEFT + 20, TOP), overlap=8)


def test_first_output(tmp_path):
    class Two(torch.nn.Module):
        def forward(self, image):
            return image + 1, image

    engine = TorchEngine(str(save(tmp_path / "two.pt2", module=Two())), "cpu")
    assert (engine.run(np.zeros((3, SIZE, SIZE), dtype="float32")) == 1).all()


def test_description(tmp_path, model):
    model.to_json(tmp_path / "model.json")
    read = rh.Model.from_json(tmp_path / "model.json", device="cpu")
    assert read.device == "cpu" and read.image_size == SIZE
    assert isinstance(read.session, torch.nn.Module)
    assert "_engine" not in vars(pickle.loads(pickle.dumps(read)))
    with pytest.raises(ValueError, match="4 images at once"):
        _ = rh.Model(save(tmp_path / "four.pt2", 4), ["a"], 1).image_size
