"""Scalar images with WGS84 positions at native pixel centres."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orsia_foundations.precision import Float


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class GeolocatedImage2D[P: Float]:
    """One scalar quantity and the horizontal positions of its native pixel centres.

    The 2D suffix refers to the latitude and longitude at each centre. Arrays share
    a nonempty native (row, column) shape. The image copies them without changing
    their dtype and marks them read-only.

    Attributes:
        values: Float32 or float64 pixel values, finite wherever `valid` is true.
        valid: Boolean mask of valid pixel values, independent of geolocation.
        quantity: Nonblank name of the represented quantity.
        unit: Nonblank unit of the pixel values.
        latitude_rad: Float32 or float64 WGS84 latitude in radians, within ±π/2
            where `geolocation_valid` is true.
        longitude_rad: Float32 or float64 WGS84 longitude in radians, finite
            where `geolocation_valid` is true.
        geolocation_valid: Boolean mask of usable horizontal positions.
    """

    values: NDArray[P]
    valid: NDArray[np.bool_]
    quantity: str
    unit: str
    latitude_rad: NDArray[Float]
    longitude_rad: NDArray[Float]
    geolocation_valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        shape = self.values.shape
        if len(shape) != 2 or not all(shape):
            raise ValueError("values must form a nonempty two-dimensional image")
        if not (self.quantity.strip() and self.unit.strip()):
            raise ValueError("quantity and unit must be nonblank")
        for name, mask in (("valid", self.valid), ("geolocation_valid", self.geolocation_valid)):
            if mask.dtype != np.bool_ or mask.shape != shape:
                raise ValueError(f"{name} must be a Boolean mask aligned with the image")
            _retain(self, name, mask)
        for name, array, mask in (
            ("values", self.values, self.valid),
            ("latitude_rad", self.latitude_rad, self.geolocation_valid),
            ("longitude_rad", self.longitude_rad, self.geolocation_valid),
        ):
            _validate_and_retain(self, name, array, mask)
        if (np.abs(self.latitude_rad[self.geolocation_valid]) > np.pi / 2).any():
            raise ValueError("valid latitudes must be within ±π/2 radians")


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class GeolocatedImage3D[P: Float](GeolocatedImage2D[P]):
    """One scalar quantity and the 3D ground positions of its native pixel centres.

    The 3D suffix refers to latitude, longitude and altitude at each centre. All
    arrays keep the native (row, column) shape. Altitude requires a vertical
    reference. `geolocation_valid` marks valid 3D positions independently of value
    validity.

    Attributes:
        altitude_m: Float32 or float64 ground altitude in metres, aligned with the
            native (row, column) shape and finite where `geolocation_valid` is true.
            The image copies this array without changing its dtype and marks it read-only.
        vertical_reference: Nonblank reference for `altitude_m`.
    """

    altitude_m: NDArray[Float]
    vertical_reference: str

    def __post_init__(self) -> None:
        if not self.vertical_reference.strip():
            raise ValueError("vertical_reference must be nonblank")
        GeolocatedImage2D.__post_init__(self)
        _validate_and_retain(self, "altitude_m", self.altitude_m, self.geolocation_valid)


def _validate_and_retain[P: Float](
    image: GeolocatedImage2D[P], name: str, array: NDArray[Float], mask: NDArray[np.bool_]
) -> None:
    if array.shape != image.values.shape or array.dtype not in (
        np.dtype(np.float32),
        np.dtype(np.float64),
    ):
        raise ValueError(f"{name} must be a float32 or float64 array aligned with the image")
    if not np.isfinite(array[mask]).all():
        raise ValueError(f"valid entries in {name} must be finite")
    _retain(image, name, array)


def _retain[P: Float](
    image: GeolocatedImage2D[P], name: str, array: NDArray[Float | np.bool_]
) -> None:
    owned = array.copy()
    owned.setflags(write=False)
    object.__setattr__(image, name, owned)
