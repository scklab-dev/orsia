"""Check analytic transmission profiles and their physical parameter ranges."""

import numpy as np
import pytest

from orsia_instrument.filters import gaussian_transmission, lorentzian_transmission


@pytest.mark.parametrize(
    ("factory", "wing_fraction"),
    [(gaussian_transmission, 1 / 16), (lorentzian_transmission, 1 / 5)],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("peak", [0.0, 0.8])
def test_profile_has_requested_peak_and_fwhm(factory, wing_fraction, dtype, peak):
    law = factory(centre_nm=760.0, fwhm_nm=2.0, peak=peak)
    waves = np.array([762.0, 760.0, 759.0, 761.0, 758.0, 759.0], dtype=dtype)
    xy = np.array([[0.0, 0.1], [-0.2, 0.0]], dtype=dtype)
    expected = peak * np.array([wing_fraction, 1.0, 0.5, 0.5, wing_fraction, 0.5], dtype=np.float64)

    result = law(pixel_rc=(1, 2), focal_xy_m=xy, wavelength_nm=waves)
    other_pixel = law(pixel_rc=(3, 4), focal_xy_m=xy[1:], wavelength_nm=waves[:3])

    assert result.dtype == np.float64
    assert result.shape == waves.shape
    assert result[1] == peak
    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=0)
    np.testing.assert_array_equal(other_pixel, result[:3])


@pytest.mark.parametrize(
    ("factory", "tail"), [(gaussian_transmission, 0.0), (lorentzian_transmission, 2.5e-311)]
)
def test_profile_resolves_the_centre_and_representable_tails_for_tiny_width(factory, tail):
    law = factory(centre_nm=1.0, fwhm_nm=1e-155)
    with np.errstate(all="raise"):
        result = law(
            pixel_rc=(0, 0),
            focal_xy_m=np.zeros((1, 2), dtype=np.float32),
            wavelength_nm=np.array([2.0, 1.0], dtype=np.float32),
        )

    assert result[0] == pytest.approx(tail, rel=1e-10, abs=0)
    assert result[1] == 1.0


@pytest.mark.parametrize("factory", [gaussian_transmission, lorentzian_transmission])
@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        (dict(centre_nm=0.0), "centre_nm"),
        (dict(centre_nm=np.inf), "centre_nm"),
        (dict(fwhm_nm=-1.0), "fwhm_nm"),
        (dict(fwhm_nm=0.0), "fwhm_nm"),
        (dict(fwhm_nm=np.nan), "fwhm_nm"),
        (dict(peak=-0.01), "peak"),
        (dict(peak=1.01), "peak"),
        (dict(peak=np.nan), "peak"),
    ],
)
def test_profile_rejects_invalid_parameters_at_construction(factory, parameters, message):
    with pytest.raises(ValueError, match=message):
        factory(**({"centre_nm": 760.0, "fwhm_nm": 2.0} | parameters))
