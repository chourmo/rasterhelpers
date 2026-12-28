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

`image.data` keeps all the pixels of the bounds, also outside of the polygon.
`read` refuses more than 100 million pixels, see `max_pixels`.

A shapely geometry or bounds are in the CRS of the series; a GeoSeries or a
GeoDataFrame can be in any CRS. The images are never reprojected.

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
- Nothing is written, and overviews are not used.
- An alpha band is read as any other band; internal masks and nodata values are
  used to find the pixels without data.

## Install

```bash
pixi add --channel https://prefix.dev/urbandev rasterhelpers
```
