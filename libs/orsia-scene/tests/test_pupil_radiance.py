"""Check pupil queries against column solvers and their declared spectral support."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from math import cos, pi, radians

import numpy as np
import pytest

from orsia_foundations import forwarddiff as fd
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.radiometry import (
    HasPupilTimeBreaks,
    PupilRay,
    PupilTimeBreaks,
    RadianceSegment,
    RadianceStatus,
    TabulatedRadianceSpectrum,
)
from orsia_radiative import solar, thermal
from orsia_radiative.column import AtmosphericOptics
from orsia_radiative.irradiance import SolarIrradianceSpectrum
from orsia_radiative.radiance import SpectralRadiance
from orsia_scene.radiance import (
    SolarSceneColumn,
    ThermalSceneColumn,
    sample_table,
    solar_radiance,
    sum_radiance,
    thermal_radiance,
)

NM = SpectralCoordinate.WAVELENGTH_NM
CM1 = SpectralCoordinate.WAVENUMBER_CM1
DISTANCE = 1.5e11
RAY = PupilRay(
    np.array([1.0, 2.0, 3.0], dtype=np.float64), np.array([0, 0, -1], dtype=np.float64), "ITRF"
)


def test_table_interpolates_in_native_coordinate_before_density_conversion():
    def segment(bounds, values):
        return RadianceSegment(
            np.array(bounds, dtype=np.float64), np.array(values, dtype=np.float64)
        )

    class Table:
        def tabulated_spectrum(self, ray, t_s):
            if t_s < 0:
                return RadianceStatus.MISSING_SURFACE
            if t_s == 0:
                return "zero"
            return TabulatedRadianceSpectrum(
                CM1,
                (
                    segment([9000, 10000], [1, 1]),
                    segment([10000, 15000], [2, 4]),
                    segment([20000, 21000], [5, 6]),
                ),
            )

    field = sample_table(Table())
    query = np.array([800, 1000, 800], dtype=np.float64)
    np.testing.assert_allclose(
        field.spectrum(RAY, 1, query), [3 * 12500 / 800, 20, 3 * 12500 / 800]
    )
    assert (
        field.spectrum(RAY, 1, np.array([600], dtype=np.float64))
        is RadianceStatus.OUTSIDE_SPECTRAL_SUPPORT
    )
    assert field.spectrum(RAY, -1, query) is RadianceStatus.MISSING_SURFACE
    np.testing.assert_array_equal(field.spectrum(RAY, 0, query), np.zeros_like(query))


def test_table_discontinuity_distinguishes_adjacent_wavelengths():
    class Table:
        def tabulated_spectrum(self, ray, t_s):
            return TabulatedRadianceSpectrum(
                CM1,
                tuple(
                    RadianceSegment(
                        np.array([a, a + 500], dtype=np.float64),
                        np.full(2, value, dtype=np.float64),
                    )
                    for a, value in ((16000, 1), (16500, 2))
                ),
            )

    edge = 1e7 / 16500
    query = np.array([np.nextafter(edge, 0), edge, np.nextafter(edge, np.inf)], dtype=np.float64)
    actual = sample_table(Table()).spectrum(RAY, 1, query)
    np.testing.assert_allclose(actual, np.array([2, 2, 1], dtype=np.float64) * 1e7 / query**2)


def solar_column(dtype, *, azimuth=67):
    points = np.array([500, 600, 700], dtype=dtype)
    grid = SpectralGrid(NM, points)
    optics = AtmosphericOptics(
        grid,
        absorption_depth=np.full((2, 3), 0.1, dtype=dtype),
        rayleigh_depth=np.full((2, 3), 0.08, dtype=dtype),
    )
    return SolarSceneColumn(
        optics, solar.SolarAngles(42, 33, azimuth), DISTANCE * 2, np.full(3, 0.3, dtype=dtype)
    )


def test_sum_radiance_propagates_breaks_and_requires_a_common_epoch():
    epoch = datetime(2026, 1, 1, tzinfo=UTC)
    zero = thermal_radiance(lambda ray, t_s, lambda_nm: "zero")
    a = thermal_radiance(
        lambda ray, t_s, lambda_nm: "zero", time_breaks=PupilTimeBreaks(epoch, (1, 3))
    )
    b = thermal_radiance(
        lambda ray, t_s, lambda_nm: "zero", time_breaks=PupilTimeBreaks(epoch, (2, 3))
    )
    result = sum_radiance((zero, a, b))
    assert isinstance(result, HasPupilTimeBreaks)
    assert result.time_breaks == PupilTimeBreaks(epoch, (1, 2, 3))
    c = thermal_radiance(
        lambda ray, t_s, lambda_nm: "zero", time_breaks=PupilTimeBreaks(epoch + timedelta(days=1))
    )
    with pytest.raises(ValueError, match="UTC epoch"):
        sum_radiance((a, c))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("max_order", [0, 2])
def test_solar_column_at_pupil_matches_solver_with_caller_settings(dtype, max_order):
    column = solar_column(dtype)
    grid = column.optics.grid.points
    spectrum = SolarIrradianceSpectrum(
        np.array([450, 750], dtype=dtype), np.array([2, 8], dtype=dtype)
    )
    controls = solar.ScatteringDiscretization(
        max_order=max_order, angular_order=3, layer_subdivisions=2
    )
    request = grid[[2, 0, 2, 1]]

    def provider(ray, t_s, wavelength):
        assert ray is RAY and t_s == 7.5
        assert not wavelength.flags.writeable
        np.testing.assert_array_equal(wavelength, request)
        return column

    field = solar_radiance(provider, spectrum, reference_distance_m=DISTANCE, controls=controls)
    spectrum.irradiance_per_nm[:] = 0
    irradiance = np.array([3, 5, 7], dtype=dtype) / 4
    direct_call = solar.radiance(
        column.optics,
        angles=column.angles,
        irradiance=irradiance,
        surface_reflectance=column.reflectance,
        controls=controls,
    ).density
    actual = field.spectrum(RAY, 7.5, request)
    assert isinstance(actual, np.ndarray) and isinstance(direct_call, np.ndarray)
    assert actual.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(actual, direct_call[[2, 0, 2, 1]])
    if max_order:
        azimuth_zero = solar.radiance(
            column.optics,
            angles=replace(column.angles, relative_azimuth_deg=0),
            irradiance=irradiance,
            surface_reflectance=column.reflectance,
            controls=controls,
        ).density
        assert not np.allclose(direct_call, azimuth_zero)
    else:
        mu0, mu = cos(radians(42)), cos(radians(33))
        expected = irradiance * mu0 * 0.3 / pi * np.exp(-0.36 * (1 / mu0 + 1 / mu))
        np.testing.assert_allclose(direct_call, expected, rtol=2e-6)


def test_solar_wavenumber_density_conversion_and_spectral_gaps():
    points = np.array([10000, 12500, 20000, 25000], dtype=np.float64)
    grid = SpectralGrid(CM1, points, breaks=(2,))
    column = SolarSceneColumn(
        AtmosphericOptics(grid, absorption_depth=np.zeros((1, 4), dtype=np.float64)),
        solar.SolarAngles(0, 0, 0),
        DISTANCE,
        np.ones(4, dtype=np.float64),
    )
    waves = np.array([400, 1000], dtype=np.float64)
    source = SolarIrradianceSpectrum(waves, np.array([1.5, 4.5], dtype=np.float64))
    field = solar_radiance(
        lambda *_: column,
        source,
        reference_distance_m=DISTANCE,
        controls=solar.ScatteringDiscretization(max_order=0),
    )
    request = np.array([900, 400, 500, 800, 900], dtype=np.float64)
    np.testing.assert_allclose(
        field.spectrum(RAY, 0, request), (1.5 + (request - 400) / 200) / pi, rtol=1e-14
    )
    for missing in (400 - 1e-6, 1000 + 1e-6, 600):
        assert (
            field.spectrum(RAY, 0, np.array([450, missing], dtype=np.float64))
            is RadianceStatus.OUTSIDE_SPECTRAL_SUPPORT
        )


def test_solar_distinguishes_known_zero_unknown_diffuse_and_missing_irradiance():
    column = solar_column(np.float32)
    waves = np.array([550, 650], dtype=np.float32)
    source = SolarIrradianceSpectrum(waves, np.ones_like(waves))
    controls = solar.ScatteringDiscretization(max_order=0)

    def field(provider, controls=controls):
        return solar_radiance(provider, source, reference_distance_m=DISTANCE, controls=controls)

    np.testing.assert_array_equal(
        field(lambda *_: "zero").spectrum(RAY, 0, waves), np.zeros_like(waves)
    )
    shadow = field(lambda *_: RadianceStatus.UNKNOWN_ILLUMINATION, replace(controls, max_order=2))
    assert shadow.spectrum(RAY, 0, waves) is RadianceStatus.UNKNOWN_ILLUMINATION
    assert field(lambda *_: column).spectrum(RAY, 0, waves) is RadianceStatus.MISSING_IRRADIANCE
    with pytest.raises(ValueError, match="positive"):
        solar_radiance(lambda *_: column, source, reference_distance_m=0, controls=controls)
    with pytest.raises(ValueError, match="two wavelengths"):
        solar_radiance(
            lambda *_: column,
            SolarIrradianceSpectrum(waves[:1], waves[:1]),
            reference_distance_m=DISTANCE,
            controls=controls,
        )
    with pytest.raises(ValueError, match="explicit"):
        field(lambda *_: column, None)


def thermal_column(dtype):
    grid = SpectralGrid(NM, np.array([8000, 10000, 12000], dtype=dtype))
    optics = AtmosphericOptics(grid, absorption_depth=np.full((2, 3), 0.3, dtype=dtype))
    return ThermalSceneColumn(
        optics, np.array([270, 245], dtype=dtype), 292, np.full(3, 0.88, dtype=dtype), 0.8
    )


def test_thermal_column_samples_only_its_support():
    column = thermal_column(np.float32)
    points = column.optics.grid.points
    expected = thermal.radiance(
        column.optics,
        layer_temperatures_k=column.layer_temperatures_k,
        surface_temperature_k=column.surface_temperature_k,
        surface_emissivity=column.emissivity,
        view_zenith_cosine=column.view_zenith_cosine,
    ).density
    request = np.array([9000, 12000, 8000, 9000], dtype=np.float64)
    field = thermal_radiance(lambda *_: column)
    result = field.spectrum(RAY, 0, request)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, np.interp(request, points, expected), rtol=1e-7)
    assert (
        field.spectrum(RAY, 0, np.array([13000, 9000], dtype=np.float64))
        is RadianceStatus.OUTSIDE_SPECTRAL_SUPPORT
    )
    missing = thermal_radiance(lambda *_: RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT)
    assert missing.spectrum(RAY, 0, request) is RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT
    np.testing.assert_array_equal(
        thermal_radiance(lambda *_: "zero").spectrum(RAY, 0, request), np.zeros_like(request)
    )


def test_thermal_fine_wavenumber_grid_interpolates_in_wavelength():
    fine = np.float32(7000) + np.spacing(np.float32(7000)) * np.array([1, 2], dtype=np.float32)
    rounded = 1e7 / fine
    assert rounded[0] == rounded[1]
    points = np.concatenate((np.array([6000, 6200, 6400], dtype=np.float32), fine))
    grid = SpectralGrid(CM1, points, breaks=(3,))
    optics = AtmosphericOptics(grid, absorption_depth=np.zeros((1, points.size), dtype=np.float32))
    column = ThermalSceneColumn(
        optics,
        np.array([280], dtype=np.float32),
        292,
        np.array([0.3, 0.4, 0.5, 0.2, 0.8], dtype=np.float32),
        1,
    )
    native = thermal.radiance(
        column.optics,
        layer_temperatures_k=column.layer_temperatures_k,
        surface_temperature_k=column.surface_temperature_k,
        surface_emissivity=column.emissivity,
        view_zenith_cosine=column.view_zenith_cosine,
    ).density
    assert isinstance(native, np.ndarray)
    left_nm, right_nm = 1e7 / fine[::-1].astype(np.float64)
    endpoints_nm = np.array([left_nm, right_nm], dtype=np.float64)
    left, right = native[-2:][::-1].astype(np.float64) * (1e7 / endpoints_nm**2)
    field = thermal_radiance(lambda *_: column)
    request = np.array([right_nm, (left_nm + right_nm) / 2, left_nm], dtype=np.float64)
    result = field.spectrum(RAY, 0, request)
    assert isinstance(result, np.ndarray) and result.dtype == np.float32
    np.testing.assert_allclose(result, [right, (left + right) / 2, left], rtol=1e-7, atol=0)
    assert (
        field.spectrum(RAY, 0, np.array([1500], dtype=np.float64))
        is RadianceStatus.OUTSIDE_SPECTRAL_SUPPORT
    )


def test_thermal_rejects_wavelength_density_out_of_output_range(monkeypatch):
    grid = SpectralGrid(CM1, np.array([6000, 8000], dtype=np.float32))
    native = SpectralRadiance(grid, np.full_like(grid.points, np.finfo(np.float32).max))
    monkeypatch.setattr(thermal, "radiance", lambda *args, **kwargs: native)
    field = thermal_radiance(lambda *_: thermal_column(np.float32))
    with pytest.raises(ValueError, match="output dtype"):
        field.spectrum(RAY, 0, np.array([1250], dtype=np.float64))


def test_thermal_rejects_dual_and_scattering():
    column = thermal_column(np.float64)
    grid = column.optics.grid
    absorption = column.optics.absorption_depth
    assert isinstance(absorption, np.ndarray)
    with_dual = replace(
        column,
        optics=AtmosphericOptics(grid, absorption_depth=fd.Dual(absorption, absorption[..., None])),
    )
    scattering = replace(
        column,
        optics=AtmosphericOptics(grid, absorption_depth=absorption, rayleigh_depth=absorption),
    )
    with pytest.raises(ValueError, match="ordinary"):
        thermal_radiance(lambda *_: with_dual).spectrum(RAY, 0, grid.points)
    with pytest.raises(ValueError, match="scattering"):
        thermal_radiance(lambda *_: scattering).spectrum(RAY, 0, grid.points)


class Constant:
    def __init__(self, value):
        self.value = value

    def spectrum(self, ray, t_s, lambda_nm):
        assert ray is RAY and t_s == 3
        assert not lambda_nm.flags.writeable
        return self.value


def test_sum_preserves_order_dtype_and_missing_term_on_concurrent_calls():
    waves = np.array([11000, 9000, 11000], dtype=np.float64)
    emission = thermal_radiance(lambda *_: thermal_column(np.float64))
    sunlight = Constant(np.array([1, 2, 1], dtype=np.float32))
    summed = sum_radiance((sunlight, emission))
    expected = sunlight.value + emission.spectrum(RAY, 3, waves)
    for workers in (1, 2, 4):
        with ThreadPoolExecutor(workers) as pool:
            for result in pool.map(lambda _: summed.spectrum(RAY, 3, waves), range(8)):
                np.testing.assert_array_equal(result, expected)
    missing = sum_radiance((sunlight, Constant(RadianceStatus.MISSING_SURFACE)))
    assert missing.spectrum(RAY, 3, waves) is RadianceStatus.MISSING_SURFACE
    single = sum_radiance((sunlight,)).spectrum(RAY, 3, waves)
    assert isinstance(single, np.ndarray)
    assert single.dtype == np.float32


def test_radiance_validates_query_and_sum():
    waves = np.array([9000, 10000, 11000], dtype=np.float32)
    with pytest.raises(ValueError, match="at least one"):
        sum_radiance(())
    with pytest.raises(ValueError, match="finite positive"):
        thermal_radiance(lambda *_: "zero").spectrum(RAY, 0, -waves)
    with pytest.raises(ValueError, match="elapsed"):
        thermal_radiance(lambda *_: "zero").spectrum(RAY, np.nan, waves)
    for values in (waves[:2], -waves, np.array([1, 2, np.nan], dtype=np.float32)):
        with pytest.raises(ValueError, match="nonnegative"):
            sum_radiance((Constant(values),)).spectrum(RAY, 3, waves)
    bright = Constant(np.full_like(waves, np.finfo(np.float32).max))
    with pytest.raises(ValueError, match="exceeds"):
        sum_radiance((bright, bright)).spectrum(RAY, 3, waves)
