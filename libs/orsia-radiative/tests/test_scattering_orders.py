import numpy as np
import pytest

from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_radiative.aerosol import AerosolOptics
from orsia_radiative.column import AtmosphericOptics
from orsia_radiative.solar import (
    ScatteringDiscretization,
    SolarAngles,
    radiance,
    scattering_orders,
)


@pytest.mark.parametrize("moments", [None, 4])
def test_orders_match_historical_mixed_case(moments):
    # Historical test_sos.scene_inputs, evaluated with the original native solver.
    # Its 20 degree azimuth refers to photon propagation; the outward angle is 200.
    dtype = np.float64
    grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, np.array([12000, 12001], dtype=dtype))
    absorption = np.array([[0.01, 0.02], [0.02, 0.02]], dtype=dtype)
    rayleigh = np.array([[0.04, 0.03], [0.01, 0.02]], dtype=dtype)
    dust = np.array([[0.01, 0.01], [0.04, 0.03]], dtype=dtype)
    aerosol = AerosolOptics(
        extinction_depth=dust,
        scattering_depth=dust,
        asymmetry=np.array([[0.2, -0.1], [0.4, 0]], dtype=dtype),
    )
    optics = AtmosphericOptics(
        grid, absorption_depth=absorption, rayleigh_depth=rayleigh, aerosol=aerosol
    )
    result = scattering_orders(
        optics,
        irradiance=np.array([8, 10], dtype=dtype),
        surface_reflectance=np.array([0.2, 0], dtype=dtype),
        angles=SolarAngles(30, 20, 200),
        controls=ScatteringDiscretization(3, 4, 3, moments),
    )
    expected = (
        [
            [0.33054202457319687, 0.0],
            [0.08773234151096873, 0.07025238910486056],
            [0.01429630564453687, 0.008052351682217325],
            [0.002340538405555645, 0.0010978913598470312],
        ]
        if moments is None
        else [
            [0.3313056751774704, 0.0],
            [0.08784465795876611, 0.07025238910486056],
            [0.014160599513451402, 0.008052351682217325],
            [0.002299098272614654, 0.0010978913598470312],
        ]
    )
    np.testing.assert_allclose(result, expected, rtol=5e-14, atol=0)


def test_transparent_solar_column_and_invalid_scattering_models():
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([500, 600], dtype=np.float32))
    empty = np.zeros((1, 2), dtype=np.float32)
    optics = AtmosphericOptics(grid, absorption_depth=empty)
    white = np.ones(2, dtype=np.float32)
    kwargs = dict(irradiance=white, surface_reflectance=white, angles=SolarAngles(0, 0, 0))
    result = scattering_orders(optics, controls=ScatteringDiscretization(), **kwargs)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[0], 1 / np.pi)
    np.testing.assert_array_equal(result[1:], 0)
    with pytest.raises(ValueError, match="controls"):
        radiance(
            AtmosphericOptics(grid, absorption_depth=empty, rayleigh_depth=empty + 1), **kwargs
        )
    with pytest.raises(ValueError, match="asymmetry"):
        AerosolOptics(extinction_depth=empty, scattering_depth=empty, asymmetry=empty + 0.9)
    with pytest.raises(ValueError, match="zenith"):
        SolarAngles(0, 90, 0)
    with pytest.raises(ValueError, match="azimuth"):
        SolarAngles(0, 0, np.inf)
    with pytest.raises(ValueError, match="integers"):
        ScatteringDiscretization(layer_subdivisions=0)
    with pytest.raises(ValueError, match="moments"):
        ScatteringDiscretization(angular_order=2, delta_m_moments=5)


def test_delta_m_rejects_negative_residual_radiance():
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([500, 600], dtype=np.float64))
    depth = np.full((1, 2), 0.2, dtype=np.float64)
    aerosol = AerosolOptics(
        extinction_depth=depth, scattering_depth=depth, asymmetry=np.full_like(depth, 0.8)
    )
    column = AtmosphericOptics(grid, absorption_depth=np.zeros_like(depth), aerosol=aerosol)
    with pytest.raises(ValueError, match="negative order radiance"):
        radiance(
            column,
            irradiance=np.ones_like(grid.points),
            surface_reflectance=np.zeros_like(grid.points),
            angles=SolarAngles(0, 0, 0),
            controls=ScatteringDiscretization(1, 2, 1, 2),
        )
