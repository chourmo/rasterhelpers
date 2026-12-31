# Changelog

Changes of rasterhelpers, by version. Versions are published on the
`https://prefix.dev/urbandev` conda channel.

## 0.8.1 (2026-12-31)

- `rasterize_to_folder` is two to four times faster to draw land covers whose large
  polygons were cut in pieces before, as `split_polygons` of geometryhelpers does. A few
  pixels on the outlines can change.
- `rasterize_to_folder` no longer fills the holes of a very large polygon in some squares
  of 500 pixels: buildings could take the code of the ground around them. Make again the
  tiles drawn from files with polygons of hundreds of thousands of points.

## 0.8.0 (2026-12-31)

- `rasterize_to_folder` reads GeoParquet files, with the `bbox` column that geopandas
  writes with `write_covering_bbox=True`: a single file by department is enough.

## 0.7.0 (2026-12-31)

- `rasterize_to_folder`: the codes of polygons, such as those of CoSIA (land cover of
  the IGN), written in a folder of tiles that `RasterSeries` reads. Called again, with a
  larger area or after an interruption, it only makes the missing tiles. It needs
  rasterio, optional.
- `sample` takes the coordinates of the points in the CRS of the series, a DataFrame with
  the columns `x` and `y`, and is faster: the points already in this CRS are not
  projected again.

## 0.6.0 (2026-12-30)

- `read`, `groups`, `map` and the models average the JPEG images while decoding them
  when `factor` is 2, 4 or 8: 4 to 8 times faster in our tests. The values change by a
  few levels at most from the mean of the pixels. The blocks which have pixels without
  data, the images with a nodata value and the other formats are read as before.
- Pillow is now required.
- `windows`, `segment`, `segment_to_folder` and `detect` have a `layout`: with
  `"bands"`, the windows are moved along rows or columns to need fewer of them. The
  default, `"grid"`, does not change.
- `windows(buffer=)`: a distance added around the area.
- `segment_to_folder` computes once a window shared by several tiles.

## 0.5.0 (2026-12-29)

- `RasterSeries.segment_to_folder`: the classes of `segment` for an area of any size,
  written in a folder of tiles that `RasterSeries` reads. Called again after an
  interruption, it only computes the missing tiles.
- `Model` takes the PyTorch files of `torch.export.save` (`.pt2`) too, with PyTorch
  (optional): `device` is the graphics card (CUDA, or MPS on a Mac) or the processor.

## 0.4.0 (2026-12-28)

- Models in the ONNX format, with onnxruntime (optional): `Model` keeps the classes,
  the resolution and the normalization (`to_json`, `from_json`),
  `RasterSeries.segment` gives the class of each pixel of an area and
  `RasterSeries.detect` the boxes of the objects (YOLO 5, 7 and 8).
- `RasterSeries.windows`: square windows of a fixed size which cover an area.

## 0.3.0 (2026-12-28)

- Obstacles around points, on a surface model: `RasterSeries.sunlight` (shade at
  some times), `RasterSeries.sky_view` (sky view factor) and `RasterSeries.horizon`
  (angles by direction). `sun_position` gives the position of the sun, without
  another package.

## 0.2.0 (2026-12-28)

- Many polygons, by groups of neighbors: `RasterSeries.map` (a function on the
  image of each polygon), `RasterSeries.zonal` (statistics, for polygons of any
  size) and `RasterSeries.groups` (`Group`). The blocks of a group are read once,
  the groups are computed in several threads, or in processes. The very large
  polygons are cut in pieces.
- The mask of the polygons is computed faster.

## 0.1.0 (not published)

- First version: `RasterSeries`, a folder of aligned GeoTIFF tiles read as one
  raster (`from_folder`, `to_parquet`, `from_parquet`, `sample` for points and
  `read` for an area), `Grid`, `Raster` and `report`.
- `Raster` in computations (operators and functions of numpy), `with_data`,
  `astype`, `equals`, `crop`, `coarsen`, `align`, `stats`, `zonal`, `to_frame`,
  `to_geodataframe`, `from_frame`, `to_tiff` and `plot`.
