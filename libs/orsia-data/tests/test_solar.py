from pathlib import Path

import numpy as np
import pytest

from orsia_data.errors import InconsistentProduct, MissingCapability
from orsia_data.products.lisird import (
    open_lisird,
    read_lisird_solar_irradiance_spectrum,
)
from orsia_radiative.irradiance import SolarIrradianceSpectrum


def test_read_solar_csv_preserves_optional_fields_and_owns_arrays(tmp_path: Path) -> None:
    path = tmp_path / "solar.csv"
    path.write_text(
        "# local fixture\n"
        "wavelength (nm),irradiance (W/m^2/nm),uncertainty (W/m^2/nm),bandwidth (nm)\n"
        "202.0,1.0,0.1,0.025\n203.0,2.0,0.2,0.025\n"
    )
    spectrum = read_lisird_solar_irradiance_spectrum(path)
    assert isinstance(spectrum, SolarIrradianceSpectrum)
    assert spectrum.wavelengths_nm.dtype == np.float64
    np.testing.assert_array_equal(spectrum.uncertainty_per_nm, [0.1, 0.2])
    np.testing.assert_array_equal(spectrum.bandwidth_nm, [0.025, 0.025])
    assert spectrum.irradiance_per_nm.flags.writeable
    source = open_lisird(path, reference_distance_au=1.1)
    path.unlink()
    selection = source.solar_irradiance((203, 210), require_uncertainty=True)
    assert selection.reference_distance_au == 1.1
    np.testing.assert_array_equal(source.spectrum.wavelengths_nm, [202, 203])
    np.testing.assert_array_equal(selection.spectrum.wavelengths_nm, [203])
    np.testing.assert_array_equal(selection.spectrum.irradiance_per_nm, [2])
    np.testing.assert_array_equal(selection.spectrum.uncertainty_per_nm, [0.2])
    np.testing.assert_array_equal(selection.spectrum.bandwidth_nm, [0.025])
    selection.spectrum.irradiance_per_nm.fill(0)
    assert source.spectrum.irradiance_per_nm[1] == 2


def test_solar_float32_checks_order_after_rounding(tmp_path: Path) -> None:
    path = tmp_path / "solar.csv"
    header = "wavelength (nm),irradiance (W/m^2/nm)\n"
    path.write_text(header + "500,1.25\n501,2.5\n")
    spectrum = read_lisird_solar_irradiance_spectrum(path, dtype=np.float32)
    assert spectrum.wavelengths_nm.dtype == spectrum.irradiance_per_nm.dtype == np.float32
    np.testing.assert_array_equal(spectrum.irradiance_per_nm, [1.25, 2.5])
    path.write_text(header + "500,1.25\n500.000001,2.5\n")
    with pytest.raises(ValueError, match="strictly increasing"):
        read_lisird_solar_irradiance_spectrum(path, dtype=np.float32)


HEADER = "wavelength (nm),irradiance (W/m^2/nm)\n"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "# nothing\n\n",
        HEADER,
        "<html>error</html>",
        HEADER + "500\n",
        HEADER + "500,1,2\n",
        HEADER + ",1\n",
        HEADER + "500,\n",
        HEADER + "wrong,1\n",
        HEADER + "nan,1\n",
        HEADER + "500,inf\n",
        HEADER + "0,1\n",
        HEADER + "500,-1\n",
        HEADER + "500,1\n500,2\n",
        HEADER + "1000,1\n500,2\n",
        HEADER + '"500,1\n',
        HEADER.rstrip() + ",uncertainty (W/m^2/nm)\n500,1,-1\n",
        HEADER.rstrip() + ",uncertainty (W/m^2/nm),bandwidth (nm)\n500,1,0,0\n",
    ],
)
def test_reject_bad_csv(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(InconsistentProduct):
        read_lisird_solar_irradiance_spectrum(path)


def test_io_errors_and_invalid_utf8(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_lisird_solar_irradiance_spectrum(tmp_path / "absent.csv")
    path = tmp_path / "bad.csv"
    path.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="could not read"):
        read_lisird_solar_irradiance_spectrum(path)


@pytest.mark.parametrize("optional", [False, True])
def test_irregular_grid_ownership_and_missing_fields(tmp_path: Path, optional: bool) -> None:
    path = tmp_path / "native.csv"
    path.write_text(
        HEADER.rstrip()
        + (",uncertainty (W/m^2/nm)" if optional else "")
        + "\n"
        + ("500,1,0\n750,2,0.1\n1000,3,0.2\n" if optional else "500,1\n750,2\n1000,3\n")
    )
    native = read_lisird_solar_irradiance_spectrum(path)
    assert (native.uncertainty_per_nm is not None) == optional
    assert native.bandwidth_nm is None
    for field in (native.wavelengths_nm, native.irradiance_per_nm, native.uncertainty_per_nm):
        if field is not None:
            assert field.flags.writeable


def test_solar_missing_information_and_empty_interval(tmp_path: Path) -> None:
    path = tmp_path / "solar.csv"
    path.write_text(HEADER + "500,1\n503,2\n")
    unknown = open_lisird(path)
    assert unknown.reference_distance_au is None
    with pytest.raises(MissingCapability, match="distance"):
        unknown.solar_irradiance((500, 503))
    source = open_lisird(path, reference_distance_au=1.0)
    with pytest.raises(MissingCapability, match="uncertainty"):
        source.solar_irradiance((500, 503), require_uncertainty=True)
    with pytest.raises(MissingCapability, match="no solar samples"):
        source.solar_irradiance((501, 502))
    with pytest.raises(ValueError, match="interval"):
        source.solar_irradiance((503, 502))
    with pytest.raises(ValueError, match="reference_distance"):
        open_lisird(path, reference_distance_au=np.nan)
