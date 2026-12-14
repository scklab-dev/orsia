import numpy as np
import pytest

from orsia_foundations.grid import SpectralCoordinate, SpectralGrid, convert_spectral_grid
from orsia_radiative.scattering import (
    angstrom_optical_depth,
    henyey_greenstein_phase,
    rayleigh_optical_depth,
    rayleigh_phase,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_prescribed_optics_keep_dimensionless_depth_on_reciprocal_grid(dtype):
    nm = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([500, 1000], dtype=dtype))
    wn = convert_spectral_grid(nm, SpectralCoordinate.WAVENUMBER_CM1)
    molecules = np.array([1e25, 3e25], dtype=dtype)
    kwargs = dict(reference_cross_section_m2=4e-31, reference_wavelength_nm=500.0)
    rayleigh = rayleigh_optical_depth(nm, molecules, **kwargs)
    assert rayleigh.dtype == dtype
    np.testing.assert_allclose(rayleigh, [[4e-6, 2.5e-7], [1.2e-5, 7.5e-7]])
    np.testing.assert_allclose(rayleigh_optical_depth(wn, molecules, **kwargs), rayleigh[:, ::-1])
    aerosol = angstrom_optical_depth(
        wn, reference_optical_depth=0.3, reference_wavelength_nm=500, angstrom_exponent=2
    )
    np.testing.assert_allclose(aerosol, [0.075, 0.3])
    assert aerosol.dtype == dtype


def test_scattering_phase_normalization_and_hg_first_moment():
    cosine, weights = np.polynomial.legendre.leggauss(32)
    np.testing.assert_allclose((weights @ rayleigh_phase(cosine)) / 2, 1)
    for g in (-0.42, 0.0, 0.4):
        phase = henyey_greenstein_phase(cosine, asymmetry=g)
        np.testing.assert_allclose((weights @ phase) / 2, 1, atol=5e-15)
        np.testing.assert_allclose(weights @ (phase * cosine) / 2, g, atol=5e-15)
    with pytest.raises(ValueError, match="cosines"):
        rayleigh_phase(np.array([1.01], dtype=np.float64))
    with pytest.raises(ValueError, match="asymmetry"):
        henyey_greenstein_phase(cosine, asymmetry=1.0)


def test_invalid_prescribed_depths():
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([200, 400], dtype=np.float64))
    with pytest.raises(ValueError, match="dry-air"):
        rayleigh_optical_depth(
            grid, -grid.points, reference_cross_section_m2=1, reference_wavelength_nm=500
        )
    with pytest.raises(ValueError, match="reference"):
        angstrom_optical_depth(
            grid, reference_optical_depth=-1, reference_wavelength_nm=500, angstrom_exponent=0
        )
    with pytest.raises(ValueError, match="exponent"):
        angstrom_optical_depth(
            grid, reference_optical_depth=1, reference_wavelength_nm=500, angstrom_exponent=np.inf
        )
    with pytest.raises(ValueError, match="finite support"):
        angstrom_optical_depth(
            grid, reference_optical_depth=1e308, reference_wavelength_nm=500, angstrom_exponent=2
        )
    assert np.all(
        angstrom_optical_depth(
            grid, reference_optical_depth=0, reference_wavelength_nm=500, angstrom_exponent=3
        )
        == 0
    )
