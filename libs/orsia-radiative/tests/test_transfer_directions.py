from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from orsia_foundations import forwarddiff as fd
from orsia_foundations.bands import BandResponse
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_radiative import schwarzschild, solar, thermal
from orsia_radiative.aerosol import AerosolOptics
from orsia_radiative.column import AtmosphericOptics, transmission
from orsia_radiative.radiance import SpectralRadiance


def grid(dtype=np.float64):
    return SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([9000, 11000], dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_schwarzschild_limits_order_and_analytic_directions(dtype):
    spectral = grid(dtype)
    tau = np.array([[0.12, 0], [0.31, 900]], dtype=dtype)
    source = np.array([[2.0, 3.0], [4.0, 6.0]], dtype=dtype)
    boundary = np.array([7.0, 10.0], dtype=dtype)

    def propagate(p):
        return schwarzschild(
            spectral,
            view_zenith_cosine=0.5,
            vertical_extinction_depth=tau * dtype(0.5) * p[0],
            source_function=source * p[1],
            incident_radiance=boundary * p[2],
        ).density

    def trace_dual(p):
        result = propagate(p)
        assert isinstance(result, fd.Dual)
        return result

    params = np.ones(3, dtype=dtype)
    got, jac = fd.jacobian(trace_dual, params, block_size=2)
    tf, tn = np.exp(-tau.astype(np.float64))
    sf, sn = source
    after_far = tf * boundary + (1 - tf) * sf
    exp_source = tn * (1 - tf) * sf + (1 - tn) * sn
    np.testing.assert_allclose(got, tn * tf * boundary + exp_source, rtol=2e-7)
    np.testing.assert_allclose(
        jac,
        np.stack(
            (
                tn * ((sf - boundary) * tf * tau[0] + (sn - after_far) * tau[1]),
                exp_source,
                tf * tn * boundary,
            ),
            axis=-1,
        ),
        rtol=3e-7,
        atol=0,
    )
    assert got.dtype == jac.dtype == dtype
    vacuum = schwarzschild(
        spectral,
        view_zenith_cosine=1.0,
        vertical_extinction_depth=np.zeros_like(tau),
        source_function=source,
        incident_radiance=boundary,
    )
    np.testing.assert_array_equal(vacuum.density, boundary)
    reversed_layers = schwarzschild(
        spectral,
        view_zenith_cosine=1.0,
        vertical_extinction_depth=tau[::-1],
        source_function=source[::-1],
        incident_radiance=boundary,
    )
    assert isinstance(reversed_layers.density, np.ndarray) and reversed_layers.density[0] < got[0]
    np.testing.assert_array_equal(fd.jacobian(trace_dual, params, block_size=1)[0], got)
    empty = schwarzschild(
        spectral,
        view_zenith_cosine=1.0,
        vertical_extinction_depth=tau[:0],
        source_function=source[:0],
        incident_radiance=boundary,
    )
    np.testing.assert_array_equal(empty.density, boundary)
    with ThreadPoolExecutor(2) as pool:
        for result in pool.map(propagate, (params, params)):
            np.testing.assert_array_equal(result, got)


def test_source_propagation_rejects_malformed_fields_and_inconsistent_directions():
    spectral = grid()
    depth = np.zeros((1, 2), dtype=np.float64)
    light = np.zeros(2, dtype=np.float64)
    with pytest.raises(ValueError, match="layer"):
        schwarzschild(
            spectral,
            view_zenith_cosine=1.0,
            vertical_extinction_depth=light,
            source_function=depth,
            incident_radiance=light,
        )
    with pytest.raises(ValueError, match="source_function"):
        schwarzschild(
            spectral,
            view_zenith_cosine=1.0,
            vertical_extinction_depth=depth,
            source_function=depth - 1,
            incident_radiance=light,
        )
    with pytest.raises(ValueError, match="cosine"):
        schwarzschild(
            spectral,
            view_zenith_cosine=0.0,
            vertical_extinction_depth=depth,
            source_function=depth,
            incident_radiance=light,
        )
    seed = fd.Dual(depth, np.zeros((1, 2, 1), dtype=np.float64))
    other = fd.Dual(light, np.zeros((2, 2), dtype=np.float64))
    with pytest.raises(ValueError, match="direction count"):
        schwarzschild(
            spectral,
            view_zenith_cosine=1.0,
            vertical_extinction_depth=seed,
            source_function=depth,
            incident_radiance=other,
        )


def test_solar_column_matches_single_beam_integral_over_black_surface():
    spectral = grid()
    tau = np.array([[0.4, 0.8]], dtype=np.float64)
    ray = 0.25 * tau
    irradiance = np.array([2.0, 5.0], dtype=np.float64)
    col = AtmosphericOptics(spectral, absorption_depth=tau - ray, rayleigh_depth=ray)
    full = solar.radiance(
        col,
        irradiance=irradiance,
        surface_reflectance=np.zeros_like(irradiance),
        angles=solar.SolarAngles(0, 0, 0),
        controls=solar.ScatteringDiscretization(1, 2, 1),
    )
    # Integrate the attenuated direct beam and its return through the layer.
    expected = irradiance * 1.5 / (4 * np.pi) * (ray[0] / tau[0]) * -np.expm1(-2 * tau[0]) / 2
    np.testing.assert_allclose(full.density, expected, rtol=3e-14)


def test_absorbing_aerosol_is_counted_once_and_active_zero_requires_controls():
    spectral = grid()
    depth = np.array([[0.03, 0.07]], dtype=np.float64)
    dust = AerosolOptics(extinction_depth=depth, scattering_depth=0 * depth, asymmetry=0 * depth)
    col = AtmosphericOptics(spectral, absorption_depth=depth, aerosol=dust)
    sun = np.ones(2, dtype=np.float64)
    kwargs = dict(irradiance=sun, surface_reflectance=sun, angles=solar.SolarAngles(0, 0, 0))
    light = solar.radiance(col, **kwargs)
    np.testing.assert_allclose(light.density, np.exp(-4 * depth[0]) / np.pi)
    scat = fd.Dual(0 * depth, np.ones((1, 2, 1), dtype=np.float64))
    col = AtmosphericOptics(spectral, absorption_depth=depth, rayleigh_depth=scat)
    with pytest.raises(ValueError, match="controls"):
        solar.radiance(col, **kwargs)
    derivative = solar.radiance(col, controls=solar.ScatteringDiscretization(1, 2, 1), **kwargs)
    assert isinstance(derivative.density, fd.Dual)
    one_sided = solar.radiance(
        AtmosphericOptics(
            spectral, absorption_depth=depth, rayleigh_depth=np.full_like(depth, 1e-7)
        ),
        controls=solar.ScatteringDiscretization(1, 2, 1),
        **kwargs,
    )
    np.testing.assert_allclose(
        derivative.density.derivatives[:, 0],
        (one_sided.density - derivative.density.value) / 1e-7,
        rtol=4e-6,
    )


@pytest.mark.parametrize("dtype,step,tol", [(np.float64, 2e-5, 3e-8), (np.float32, 3e-3, 2e-3)])
@pytest.mark.parametrize("moments", [None, 4])
def test_solar_directions_after_band_weighting(dtype, step, tol, moments):
    spectral = grid(dtype)
    depth = np.array([[0.09, 0.22], [0.15, 0.12]], dtype=dtype)
    sun = np.array([2.0, 2.2], dtype=dtype)
    band = BandResponse(spectral, np.ones_like(sun))
    controls = solar.ScatteringDiscretization(3, 3, 2, moments)
    albedo = np.array([0.38, 0.22], dtype=dtype)

    def predict(p):
        aerosol = AerosolOptics(
            extinction_depth=p[2] * depth,
            scattering_depth=p[3] * depth,
            asymmetry=p[4] * np.ones_like(depth),
        )
        col = AtmosphericOptics(
            spectral, absorption_depth=p[0] * depth, rayleigh_depth=p[1] * depth, aerosol=aerosol
        )
        opts = dict(
            angles=solar.SolarAngles(40, 55, 66),
            irradiance=sun,
            surface_reflectance=p[5] * albedo,
            controls=controls,
        )
        light = solar.radiance(col, **opts)
        return fd.matmul(band.coefficients[None, :], light.density)

    p = np.array([1.0, 0.4, 0.7, 0.32, 0.54, 0.9], dtype=dtype)
    check_directions(predict, p, step, tol)


@pytest.mark.parametrize("dtype,step,tol", [(np.float64, 1e-5, 1e-7), (np.float32, 3e-3, 2e-3)])
def test_thermal_column_directions(dtype, step, tol):
    spectral = grid(dtype)
    tau = np.array([[0.3, 0.15], [0.08, 0.25]], dtype=dtype)
    temps = np.array([287.0, 253.0], dtype=dtype)
    emissivity = np.array([0.67, 0.83], dtype=dtype)
    zero = np.zeros_like(tau)

    def predict(p):
        dust = AerosolOptics(extinction_depth=p[1] * tau, scattering_depth=zero, asymmetry=zero)
        model = AtmosphericOptics(spectral, absorption_depth=p[0] * tau, aerosol=dust)
        result = thermal.radiance(
            model,
            layer_temperatures_k=p[2] * temps,
            surface_temperature_k=p[3] * 300.0,
            surface_emissivity=p[4] * emissivity,
            view_zenith_cosine=0.67,
        )
        return result.density

    params = np.array([1.0, 0.2, 1.0, 1.0, 0.92], dtype=dtype)
    check_directions(predict, params, step, tol)


def check_directions(predict, params, step, tol):
    value, jac = fd.jacobian(predict, params, block_size=2)
    assert value.dtype == jac.dtype == params.dtype
    np.testing.assert_array_equal(fd.jacobian(predict, params, block_size=1)[0], value)
    np.testing.assert_array_equal(predict(params), value)
    for delta in (step, 0.5 * step):
        eye = np.eye(params.size, dtype=params.dtype) * delta
        central = np.stack(
            [(predict(params + d) - predict(params - d)) / (2 * delta) for d in eye], axis=-1
        )
        np.testing.assert_allclose(jac, central, rtol=tol, atol=tol * np.max(np.abs(jac)) * 0.06)


def test_dual_density_conversion_uses_jacobian_and_preserves_gaps():
    spectral = SpectralGrid(
        SpectralCoordinate.WAVELENGTH_NM,
        np.array([300, 400, 500, 600], dtype=np.float64),
        breaks=(2,),
    )
    density = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    seeds = np.arange(4, dtype=np.float64)[:, None]
    light = SpectralRadiance(spectral, fd.Dual(density, seeds))
    changed = light.to_coordinate(SpectralCoordinate.WAVENUMBER_CM1)
    assert changed.grid.breaks == (2,)
    assert isinstance(changed.density, fd.Dual) and isinstance(light.density, fd.Dual)
    ratio = spectral.points[::-1] / changed.grid.points
    np.testing.assert_allclose(changed.density.value, light.density.value[::-1] * ratio)
    np.testing.assert_allclose(
        changed.density.derivatives[:, 0], light.density.derivatives[::-1, 0] * ratio
    )
    assert light.to_coordinate(spectral.coordinate) is light


def test_column_transmission_tangent():
    spectral = grid()
    depth = np.array([[0.3, 0.5]], dtype=np.float64)
    ordinary = transmission(spectral, vertical_extinction_depth=depth, zenith_cosine=0.5)
    active = transmission(
        spectral,
        vertical_extinction_depth=fd.Dual(depth, np.ones((1, 2, 1), dtype=np.float64)),
        zenith_cosine=0.5,
    )
    assert isinstance(active, fd.Dual)
    np.testing.assert_allclose(active.value, ordinary)
    np.testing.assert_allclose(active.derivatives[:, 0], -2 * np.exp(-depth[0] * 2))


def test_schwarzschild_accepts_contiguous_but_unaligned_spectra():
    spectral = grid()
    offset_buffer = bytearray(17)
    boundary = np.ndarray((2,), dtype=np.float64, buffer=offset_buffer, offset=1)
    boundary[:] = [1.0, 2.0]
    assert boundary.flags.c_contiguous and not boundary.flags.aligned
    depth = np.zeros((1, 2), dtype=np.float64)
    got = schwarzschild(
        spectral,
        view_zenith_cosine=1.0,
        vertical_extinction_depth=depth,
        source_function=depth,
        incident_radiance=boundary,
    )
    np.testing.assert_array_equal(got.density, boundary)
