import numpy as np

from orsia_foundations.precision import Float, FloatArray

type _Buffers[P: Float] = tuple[tuple[FloatArray[P], FloatArray[P] | None] | None, ...]
type _Result[P: Float] = tuple[FloatArray[P], FloatArray[P] | None]

def schwarzschild[P: Float](
    buffers: _Buffers[P], width: int, layers: int, points: int, mu: float
) -> _Result[P]: ...
def thermal_column[P: Float](
    buffers: _Buffers[P],
    width: int,
    layers: int,
    points: int,
    wavenumber: bool,
    view_mu: float,
    angular_rule: FloatArray[np.float64],
    terms: bool,
) -> _Result[P]: ...
def solar_column[P: Float](
    buffers: _Buffers[P],
    width: int,
    layers: int,
    points: int,
    geometry: tuple[float, float, float],
    quadrature: FloatArray[np.float64],
    controls: tuple[int, int, int],
    orders: bool,
) -> _Result[P]: ...
def absorption[P: Float](
    buffers: _Buffers[P], width: int, shape: tuple[int, int, int]
) -> _Result[P]: ...
def column_transmission[P: Float](
    buffers: _Buffers[P], width: int, layers: int, points: int, mu: float
) -> _Result[P]: ...
