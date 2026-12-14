"""Read the retained five-band experiment and assemble one shared optical column per band."""

import json
from datetime import datetime
from hashlib import file_digest
from types import MappingProxyType

import numpy as np
from scipy.io import netcdf_file

from orsia_atmosphere import LayerAtmosphere, PressureProfile, hydrostatic_atmosphere
from orsia_data.products.atmosphere import read_rfm_profile
from orsia_data.products.lisird import read_lisird_solar_irradiance_spectrum
from orsia_data.products.spectroscopy import (
    read_hitran_lines,
    read_mt_ckd_water_continuum,
    read_partition_function_table,
)
from orsia_foundations import GasSpecies, SpectralCoordinate, SpectralGrid, convert_density
from orsia_radiative.aerosol import AerosolOptics
from orsia_radiative.preparation import (
    LineAbsorption,
    MTCKDWater,
    WaterDensityProducts,
    prepare_optics,
)
from orsia_radiative.scattering import angstrom_optical_depth, rayleigh_optical_depth
from orsia_spectroscopy import LineSpectroscopy
from orsia_spectroscopy.cross_sections import LayerCrossSections


def verified_receipt(directory):
    path = directory / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Set ORSIA_FIVE_BAND_INPUTS to the prepared outputs directory "
            "(see DEVELOPMENT.md)."
        )
    receipt = json.loads(path.read_text())
    hashes = receipt["sha256"]
    if isinstance(hashes, str):
        hashes = {receipt["file"]: hashes}
    for name, expected in hashes.items():
        with (directory / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Input checksum mismatch: {name}")
    return receipt


def layer_means(pressure, values, edges):
    """Pressure-average a piecewise-linear profile; never extrapolate MIPAS abundances."""
    if not np.all(np.diff(pressure) < 0) or edges[0] > pressure[0] or edges[-1] < pressure[-1]:
        raise ValueError("MIPAS pressure knots must bracket the ERA5 layers")
    means = []
    for bottom, top in zip(edges[:-1], edges[1:], strict=True):
        knots = np.r_[top, pressure[(pressure > top) & (pressure < bottom)][::-1], bottom]
        means.append(
            np.trapezoid(np.interp(knots, pressure[::-1], values[::-1]), knots) / (bottom - top)
        )
    return np.array(means, dtype=np.float64)


def read_atmosphere(base, receipt):
    # The retained ERA5 file is the normalized classic-NetCDF product (Pa, K, kg/kg).
    with netcdf_file(base / receipt["era5"], "r", mmap=False) as dataset:
        fields = dataset.variables
        dims = ("time", "pressure", "latitude", "longitude")
        if any(fields[key].dimensions != dims for key in ("t", "q")) or any(
            fields[key].units != units
            for key, units in [
                ("pressure", b"Pa"),
                ("q", b"kg kg-1"),
                ("t", b"K"),
                ("time", b"seconds since 1970-01-01"),
            ]
        ):
            raise ValueError("Unexpected ERA5 axes or units in the normalized input")
        instant = datetime.fromisoformat(receipt["valid_time"]).timestamp()
        ti, lat, lon = [
            int(np.flatnonzero(fields[k][:] == v).item())
            for k, v in [
                ("time", instant),
                ("latitude", receipt["latitude_deg"]),
                ("longitude", receipt["longitude_deg"]),
            ]
        ]
        p = fields["pressure"][:].astype(np.float64)
        t, q = (fields[key][ti, :, lat, lon].astype(np.float64) for key in ("t", "q"))
    edges = np.asarray(receipt["pressure_interfaces_pa"], dtype=np.float64)
    met = hydrostatic_atmosphere(
        PressureProfile(p, t, q), edges, bottom_altitude_m=0, gravity_m_s2=9.80665
    )
    fractions = {
        gas["species"]: np.asarray(gas["dry_air_mole_fraction"], dtype=np.float64)
        for gas in receipt["spectroscopy"]
        if "dry_air_mole_fraction" in gas
    }
    _, mp, _, mixture = read_rfm_profile(base / receipt["mipas"]["file"])
    dry = 1 - mixture[GasSpecies("H2O")]
    if np.any(dry <= 0):
        raise ValueError("MIPAS water leaves no dry air")
    for name in receipt["mipas"]["species"]:
        fractions[name] = layer_means(mp, mixture[GasSpecies(name)] / dry, edges)
    amounts = np.column_stack(
        [
            met.gas_molecules_m2[:, 0],
            *(ratio * met.dry_air_molecules_m2 for ratio in fractions.values()),
        ]
    )
    return LayerAtmosphere(
        met.altitude_boundaries_m,
        met.pressure_pa,
        met.temperature_k,
        (GasSpecies("H2O"), *map(GasSpecies, fractions)),
        met.dry_air_molecules_m2,
        amounts,
    )


def read_inputs(root):
    base, collection = root / "five-band-enriched-inputs", root / "spectroscopy/five-band"
    receipt = verified_receipt(base)
    references = verified_receipt(collection)
    atmosphere = read_atmosphere(base, receipt)
    lines = {}
    by_isotope = {(gas["species"], gas["isotopologue_id"]): gas for gas in receipt["spectroscopy"]}
    for entry in references["lines"]:
        name, local = GasSpecies(entry["species"]), entry["isotopologue_id"]
        gas = by_isotope[name, local]
        if (name, local) in lines or gas["molecule_id"] != entry["molecule_id"]:
            raise ValueError(f"Discordant or duplicate line identity: {name}, {local}")
        if any(gas[key] not in receipt["sha256"] for key in ("lines", "partition")):
            raise ValueError(f"Missing line or partition digest: {name}, {local}")
        ids = dict(molecule_id=entry["molecule_id"], isotopologue_id=local)
        # The retained experiment declares disjoint local intervals in its collection manifest.
        databases = tuple(
            read_hitran_lines(base / gas["lines"], **ids, interval_cm1=tuple(interval))
            for interval in entry["intervals_cm1"]
        )
        partition = read_partition_function_table(base / gas["partition"], **ids)
        lines[name, local] = LineSpectroscopy(
            name, databases, partition, entry["molecular_mass_kg"]
        )
    uv = {}
    for entry in references["measurements"]:
        with np.load(collection / entry["file"], allow_pickle=False) as table:
            name = entry["species"]
            if table["species"].item() != name or table["isotopologue"].item() != "all":
                raise ValueError(f"UV table identity mismatch: {name}")
            uv[name] = [
                (
                    s["temperature_k"],
                    table[f"wavelength_nm_{i}"],
                    table[f"cross_sections_m2_per_molecule_{i}"],
                )
                for i, s in enumerate(entry["spectra"])
            ]
    directory = root / "spectroscopy/mt-ckd-4.3"
    continuum = verified_receipt(directory)
    if continuum["edition"] != "4.3":
        raise ValueError("Expected MT_CKD 4.3")
    temp = atmosphere.temperature_k
    water = read_mt_ckd_water_continuum(
        directory / continuum["file"], temperature_range_k=(temp.min(), temp.max())
    )
    native = read_lisird_solar_irradiance_spectrum(base / receipt["solar_csv"])
    solar = convert_density(
        SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, native.wavelengths_nm),
        native.irradiance_per_nm,
        SpectralCoordinate.WAVENUMBER_CM1,
    )
    return atmosphere, MappingProxyType(lines), uv, water, solar


def uv_sections(spectra, target_nm, layer_temperature):
    """Interpolate in each table's native vacuum nm, then linearly in K with endpoint holds."""
    temps = np.array([t for t, _, _ in spectra], dtype=np.float64)
    if not np.all(np.diff(temps) > 0):
        raise ValueError("UV temperatures must increase")
    rows = []
    for _, nm, values in spectra:
        if not np.all(np.diff(nm) > 0) or target_nm.min() < nm[0] or target_nm.max() > nm[-1]:
            raise ValueError("Outside native UV wavelength support")
        rows.append(np.interp(target_nm, nm, values))
    return np.column_stack(
        [np.interp(layer_temperature, temps, column) for column in np.asarray(rows).T]
    )


def prepare_band_optics(
    atmosphere,
    grid,
    *,
    lines,
    continuum,
    wing_cutoff_cm1,
    measured=(),
    rayleigh_depth=None,
    aerosol=None,
):
    """Apply the experiment's absorption conventions on one band and prepare its optics.

    Returns:
        Optical column with dimensionless layer depths on the supplied grid.
    """
    amounts = dict(zip(atmosphere.species, atmosphere.gas_molecules_m2.T, strict=True))
    water, dry = amounts["H2O"], atmosphere.dry_air_molecules_m2
    total = dry + water
    line_models = tuple(
        LineAbsorption(
            reference,
            wing_cutoff_cm1=wing_cutoff_cm1,
            shift_bound_cm1=1.0,  # Scenario bound at reference pressure, in cm^-1.
            self_fraction=amounts[reference.species] / total,
            line_convention="mt_ckd_local"
            if reference.species == "H2O" and continuum is not None
            else "truncated",
        )
        for reference in lines
    )
    fixed_tables = tuple(
        LayerCrossSections(
            species=GasSpecies(name),
            isotopologue=None,
            kind="cross_section",
            grid=grid,
            temperature_k=atmosphere.temperature_k,
            pressure_pa=atmosphere.pressure_pa,
            cross_sections_m2_per_molecule=uv_sections(
                spectra, 1e7 / grid.points, atmosphere.temperature_k
            ),
            height_edges_m=atmosphere.altitude_boundaries_m,
        )
        for name, spectra in measured
    )
    water_model = "lines_only"
    if continuum is not None:
        # Use the layer-mean densities of the retained experiment for both products.
        water_density = water / np.diff(atmosphere.altitude_boundaries_m)
        water_model = MTCKDWater(
            continuum, WaterDensityProducts(atmosphere, water_density * water, water_density * dry)
        )
    return prepare_optics(
        atmosphere,
        grid,
        lines=line_models,
        fixed_tables=fixed_tables,
        water=water_model,
        rayleigh_depth=rayleigh_depth,
        aerosol=aerosol,
    )


def solar_scattering(grid, atmosphere, physics):
    """Build the five-band scenario's Rayleigh depth and exponential aerosol profile.

    Returns:
        Rayleigh depth in (layer, point) order and aerosol optics on the same grid.
    """
    rayleigh = rayleigh_optical_depth(
        grid,
        atmosphere.dry_air_molecules_m2,
        reference_cross_section_m2=physics["rayleigh_cross_section_m2"],
        reference_wavelength_nm=1000 * physics["rayleigh_wavelength_um"],
    )
    a = physics["solar_aerosol"]
    z = (atmosphere.altitude_boundaries_m - atmosphere.altitude_boundaries_m[0]) / a[
        "scale_height_m"
    ]
    weights = np.exp(-z[:-1]) * -np.expm1(-np.diff(z)) / -np.expm1(-z[-1])
    depth = weights[:, None] * angstrom_optical_depth(
        grid,
        reference_optical_depth=a["optical_depth"],
        reference_wavelength_nm=a["reference_wavelength_nm"],
        angstrom_exponent=a["angstrom_exponent"],
    )
    aerosol = AerosolOptics(
        extinction_depth=depth,
        scattering_depth=a["single_scattering_albedo"] * depth,
        asymmetry=np.full_like(depth, a["asymmetry"]),
    )
    return rayleigh, aerosol
