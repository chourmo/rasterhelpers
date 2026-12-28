import numpy as np
import pandas as pd
import pyproj


def sun_position(
    times: pd.DatetimeIndex, longitude: float, latitude: float
) -> pd.DataFrame:
    """Position of the sun in the sky.

    Low precision formulas of the Astronomical Almanac, about 0.01 degree from 1950
    to 2050. The refraction of the air is left out: it raises the sun by half a
    degree at the horizon, and by less than 0.1 degree above 10 degrees.

    Parameters
    ----------
    times : pandas.DatetimeIndex
        Times with a time zone, such as
        ``pd.date_range("2026-06-21", periods=24, freq="h", tz="Europe/Paris")``.
    longitude, latitude : float
        Position on the earth, in degrees.

    Returns
    -------
    pandas.DataFrame
        ``azimuth``, in degrees from the north, clockwise, and ``elevation`` above
        the horizon, in degrees, negative at night. The index is ``times``.
    """
    times = check_times(times)
    since = times.tz_convert("UTC") - pd.Timestamp("2000-01-01 12:00", tz="UTC")
    days = (since / pd.Timedelta(days=1)).to_numpy(dtype="float64")
    anomaly = np.radians(357.528 + 0.9856003 * days)
    ecliptic = np.radians(
        280.460
        + 0.9856474 * days
        + 1.915 * np.sin(anomaly)
        + 0.020 * np.sin(2 * anomaly)
    )
    tilt = np.radians(23.439 - 0.0000004 * days)
    ascension = np.arctan2(np.cos(tilt) * np.sin(ecliptic), np.cos(ecliptic))
    declination = np.arcsin(np.sin(tilt) * np.sin(ecliptic))
    sidereal = 15 * (18.697374558 + 24.06570982441908 * days)
    hour = np.radians(sidereal + longitude) - ascension
    lat = np.radians(latitude)
    elevation = np.arcsin(
        np.sin(lat) * np.sin(declination)
        + np.cos(lat) * np.cos(declination) * np.cos(hour)
    )
    azimuth = np.arctan2(
        -np.sin(hour) * np.cos(declination),
        np.cos(lat) * np.sin(declination)
        - np.sin(lat) * np.cos(declination) * np.cos(hour),
    )
    return pd.DataFrame(
        {
            "azimuth": pd.array(np.degrees(azimuth) % 360, dtype="double[pyarrow]"),
            "elevation": pd.array(np.degrees(elevation), dtype="double[pyarrow]"),
        },
        index=times,
    )


def check_times(times) -> pd.DatetimeIndex:
    """Times as a DatetimeIndex, which needs a time zone."""
    times = pd.DatetimeIndex(times)
    if times.tz is None:
        raise ValueError(
            'the times have no time zone: use tz="Europe/Paris" in date_range, or '
            "tz_localize"
        )
    return times


def north(crs: pyproj.CRS, x: float, y: float) -> tuple[float, float, float]:
    """Longitude and latitude of a point of a projection, and direction of the north
    there, in degrees clockwise from the top of the grid."""
    to_degrees = pyproj.Transformer.from_crs(crs, 4326, always_xy=True)
    longitude, latitude = to_degrees.transform(x, y)
    step = -1e-4 if latitude > 89 else 1e-4
    x2, y2 = to_degrees.transform(longitude, latitude + step, direction="INVERSE")
    dx, dy = (x2 - x) * np.sign(step), (y2 - y) * np.sign(step)
    return longitude, latitude, float(np.degrees(np.arctan2(dx, dy)))
