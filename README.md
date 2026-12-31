# rasterhelpers

Read a folder of aligned GeoTIFF tiles as one raster: the values under points,
or the image of an area, without thinking about the files. The tiles can be much
larger than the memory: only the needed parts of the files are read.

```python
import rasterhelpers as rh

series = rh.RasterSeries.from_folder("ortho", bands=["red", "green", "blue"])
# RasterSeries(211 tiles, bands=['red', 'green', 'blue'], dtype='uint8',
#              Grid('EPSG:3944', origin=(1885000.0, 3135000.0), resolution=0.05,
#                   tile_size=20000))
```

`from_folder` reads the headers of the files, not their names. All the files
must have the same grid (projection, resolution, size and alignment), bands and
type of pixels: the first file which differs is named in the error. A tile may
be missing.

## Values under points

```python
colors = series.sample(points)  # a GeoSeries or GeoDataFrame, in any CRS
```

A DataFrame with the index of the points and a column by band, of Arrow types.
The values are empty for the points without data. Each internal block of the
files is read once, so give all the points in one call.

## Image of an area

```python
image = series.read(polygon)  # or bounds: (xmin, ymin, xmax, ymax)
image = series.read(polygon, margin=10, factor=4)  # 10 m around, at 20 cm

image["red"]  # the array of a band
np.asarray(image)  # all the bands: bands, rows, columns
image.valid  # False without data, or outside of the polygon
image.bounds, image.transform
```

With a `factor` of 2, 4 or 8, the JPEG images are averaged while they are decoded: 4 to
8 times faster, for values a few levels at most from the mean of the pixels.

The images can be used in computations, pixel by pixel, when they have the same
position. `==` compares the pixels, as in numpy; `equals` the whole images.

```python
height = surface.align(ground) - ground  # on the pixels of ground
trees = height > 3
edges = image.with_data(skimage.feature.canny(image["red"]))  # any function

image.stats()  # count, mean, std, min, median, max of each band
image.zonal(polygons, ["count", "mean"])  # a row by polygon
image.crop(polygon)
image.coarsen(4, "max")  # or mean, sum, min

image.to_frame(), image.to_geodataframe(squares=True)  # a row by pixel
rh.Raster.from_frame(table, "EPSG:3035", 200)  # gridded data
image.to_tiff("image.tif")
image.plot()  # needs matplotlib
```

The types are those of numpy: `a - b` wraps around below 0 for `uint8`, use
`a.astype("int16") - b`.

`image.data` keeps all the pixels of the bounds, also outside of the polygon.
`read` refuses more than 100 million pixels, see `max_pixels`.

A shapely geometry or bounds are in the CRS of the series; a GeoSeries or a
GeoDataFrame can be in any CRS. The images are never reprojected.

## Many polygons

```python
def analyse(image):  # a Raster: the same as series.read(street)
    red = image["red"][image.valid]
    return {"red": red.mean(), "pixels": len(red)}

series.map(streets, analyse, margin=2, factor=4)  # a row by street
series.zonal(streets, ["count", "mean", "std"])  # statistics, without images
```

The polygons are shared in groups of neighbors. The blocks of a group are read
once, and several groups are computed at the same time, in 4 threads by default
(`workers`). `group_bytes` limits the memory of a group.

- A polygon larger than `max_pixels` (25 million), such as a very long street, is
  cut in square pieces: a row by piece, numbered in the column `piece`. To cut a
  street across its axis, cut its line before. `zonal` has no limit of size.
- The function is not called for the polygons without valid pixel: their row is
  empty.
- For a function which is mostly Python code, give a
  `ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn"))` as
  `executor`; the function must be in a module.

The groups can also be used directly:

```python
for group in series.groups(streets):
    for label, piece, image in group:
        ...
```

## Shade and sky

On a surface model (a single band: the altitude of the ground, the buildings and the
trees), the obstacles around points:

```python
surface = rh.RasterSeries.from_folder("surface")
ground = rh.RasterSeries.from_folder("ground")  # altitude of the points

day = pd.date_range("2026-06-21 05:00", "2026-06-21 22:00", freq="30min", tz="Europe/Paris")
sun = surface.sunlight(points, day, ground=ground)  # True in the sun, a column by time
sun.sum(axis=1) / 2  # hours of sun

surface.sky_view(points, ground=ground)  # sky view factor, from 0 to 1
surface.horizon(points, [0, 90, 180, 270], ground=ground)  # angles, in degrees
rh.sun_position(day, longitude=5.4, latitude=43.3)
```

An image is made of points too:

```python
image = ground.read(polygon, factor=2)
pixels = image.to_geodataframe()
sky = surface.sky_view(pixels, ground=ground)

table = pixels.get_coordinates().assign(sky=sky)
rh.Raster.from_frame(table, pixels.crs, image.resolution).to_tiff("sky.tif")
```

- The trees are opaque, also in winter, and the space under a bridge is full. With
  `ground`, a point under a tree, a bridge or a roof is in the shade and does not see
  the sky; without it, the points are on the surface.
- For a street on a bridge, leave out `ground`: its points would be under the bridge.
- On water, a LiDAR surface is often interpolated: the results are not reliable.
- `distance` is the farthest obstacle: 200 m for `sky_view`, 500 m for `horizon` and
  1 km for `sunlight`. The time grows slowly with it, but not the memory: each thread
  reads the surface up to this distance around its points. The distant relief is not
  seen.
- The surface is read at each pixel near a point, then at longer and longer steps: an
  obstacle thinner than 5 % of its distance can be missed.
- Where the surface is missing, nothing hides the sun: the number of points concerned
  is in the log.

## Polygons as tiles

```python
cover = rh.rasterize_to_folder("cosia/2023-01-01", "cosia_20cm/2023-01-01", "numero", streets)
cover.sample(points)
```

Writes the codes of the polygons of vector files, such as the land cover CoSIA of the
IGN, in a folder of GeoTIFF tiles, 20 cm by default. The tiles already there are kept:
call it again with a larger area. Use a folder by edition. It needs rasterio, optional.

The files are GeoPackages or any format read by GDAL, or GeoParquet files. A single
Parquet file for a department is the smallest to keep, about a fifth of the GeoPackages
of CoSIA on one sheet, and the tiles are then made on demand, only where they are needed:

```python
polygons = polygons.iloc[polygons.hilbert_distance().argsort()]  # sorted by place
polygons.to_parquet("cosia.parquet", write_covering_bbox=True, row_group_size=20_000)
cover = rh.rasterize_to_folder("cosia.parquet", "tiles", "numero", streets)
```

## Models

A model in the ONNX format, applied to an area much larger than its images. It needs
`onnxruntime` (`pixi add onnxruntime`), which is not installed with the package. A
model can also be a PyTorch file, see below.

```python
cars = rh.Model("cars.onnx", ["car"], resolution=0.1, std=255)
series.detect(cars, area, score=0.3)  # a box by object, with its class and score

land = rh.Model(
    "land_cover.onnx",
    ["building", "road", "tree"],  # in the order of the model, None if not used
    resolution=0.2,
    mean=[105.1, 110.9, 101.8],  # by band: the model gets (pixels - mean) / std
    std=[52.2, 45.4, 44.0],
)
cover = series.segment(land, area)  # a Raster: positions in land.classes
(cover == land.classes.index("tree")).zonal(streets, ["mean"])  # share of trees

land.to_json("land_cover.json")  # the description, next to the model
land = rh.Model.from_json("land_cover.json")
```

For a city, write the classes once in a folder of tiles, then read them as any other
series. After an interruption, the same call only computes the missing tiles:

```python
area = streets.buffer(30)
cover = series.segment_to_folder(land, "land_cover/", area, layout="bands")
cover = rh.RasterSeries.from_folder("land_cover/", bands=["class"])  # later
```

- The classes, the resolution, `mean` and `std` are in the documentation of a model. A
  wrong value gives no error, but a bad result.
- `segment` needs a score by class and pixel, `detect` the output of a YOLO model with
  upright boxes (versions 5, 7 and 8).
- The images overlap (`overlap`, in pixels), and only the core of each one is kept. A
  smaller `overlap` is faster, but the model sees less around the edges of the core:
  compare on your images.
- `layout="bands"` moves the images along rows or columns to need fewer of them than a
  regular grid. It is worth it for a thin area, such as the streets of a city.
- The graphics card is used when onnxruntime can (CUDA, or CoreML on a Mac), else the
  processor. It is not always faster, mostly for transformers: compare with
  `providers=["CPUExecutionProvider"]`.
- The models are not in the package: check their licence, and that of their training
  data.

### PyTorch

A `.pt2` file, written by `torch.export.save`, is computed by PyTorch (`pixi add
pytorch`, 2.9 or later). It is used as an ONNX file, and is worth a try when
onnxruntime does not use the graphics card well, as for transformers on a Mac:

```python
land = rh.Model("land_cover.pt2", classes, resolution=0.2, mean=mean, std=std)
```

- `device` is where it is computed: by default `"cuda"` (NVIDIA cards, on Windows and
  Linux), else `"mps"` (Mac), else `"cpu"`. Any other device of PyTorch can be given,
  such as `"xpu"` for the Intel cards, but was not tested.
- For CUDA, check that the environment has a build of PyTorch with it:
  `torch.cuda.is_available()`.
- Export the model with a free number of images: those of the threads (`workers`) are
  then computed together, which is faster on a graphics card.

```python
images = torch.zeros(2, 3, 512, 512)
free = ({0: torch.export.Dim("batch", min=1, max=64)},)
program = torch.export.export(module.eval(), (images,), dynamic_shapes=free)
torch.export.save(program, "land_cover.pt2")
```

For another use, `series.windows(area, size=512, overlap=128, factor=4)` gives the
square windows, for `map` or `groups` with the same `factor`. `layout="bands"` places
them as above, and `buffer=20` adds 20 m around the area:

```python
windows = series.windows(streets, size=512, overlap=64, layout="bands", buffer=20)
```

## Index

```python
series.to_parquet("ortho/index.parquet")
series = rh.RasterSeries.from_parquet("ortho/index.parquet")
```

A GeoParquet file, with a row by tile. The paths are relative to the index, so
that the folder can be moved.

## Grid

`series.grid` finds the tiles and the pixels without reading any file:
`grid.locate(points)` and `grid.tiles(geometry, margin=100)`.

## Log

The points and tiles without data are counted in the `rasterhelpers` logger.
Nothing is shown by default.

```python
with rh.report("report.log"):
    colors = series.sample(points)
```

## Limits

- The files need internal tiles; a file made of strips must be converted
  first (`gdal_translate -co TILED=YES`).
- Square tiles, all of the same size, with square pixels.
- Local files only.
- Overviews are not used, and not written.
- `to_tiff` needs a CRS with an EPSG code.
- An alpha band is read as any other band; internal masks and nodata values are
  used to find the pixels without data.

## Install

```bash
pixi add --channel https://prefix.dev/urbandev rasterhelpers
```
