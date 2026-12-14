"""Compare complete Next calls with a fresh process-isolated SASKTRAN2 reference."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np


def reference(column, atmosphere, physics, irradiance, *, cells, streams, runs):
    thermal = irradiance is None
    points = column.grid.points
    eps = np.full_like(points, physics["emissivity"])
    muv = np.cos(np.deg2rad(physics["viewing_zenith_deg"]))
    depth = column.absorption_depth.copy()
    rayleigh = np.zeros_like(depth) if column.rayleigh_depth is None else column.rayleigh_depth
    shared = dict(
        height_m=atmosphere.altitude_boundaries_m,
        temperature_k=atmosphere.temperature_k,
        wavenumbers_cm1=points,
        absorption_depth=column.absorption_depth,
        rayleigh_depth=rayleigh,
        mu0=np.cos(np.deg2rad(physics["solar_zenith_deg"])),
        muv=muv,
        incoming_azimuth_deg=physics["relative_azimuth_deg"],
        thermal=thermal,
        albedo=1 - eps if thermal else np.full_like(points, physics["albedo"]),
        emissivity=eps,
        surface_temperature_k=physics["surface_temperature_k"],
        irradiance=np.zeros_like(points) if thermal else irradiance,
    )
    depth += rayleigh
    if column.aerosol is not None:
        a = column.aerosol
        shared.update(
            aerosol_extinction_depth=a.extinction_depth,
            aerosol_scattering_depth=a.scattering_depth,
            aerosol_asymmetry=a.asymmetry,
        )
        depth += a.extinction_depth
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "layers.npz"
        np.savez(path, **shared)
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("sasktran2_layers.py")),
            str(path),
            "--cells",
            str(cells),
            "--streams",
            str(streams),
            "--runs",
            str(runs),
        ]
        result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, check=True)
    record = json.loads(result.stdout)
    # Catch reversed spectra, missed aerosol absorption or a wrong slant convention.
    np.testing.assert_allclose(
        record["los_optical_depth"], depth.sum(axis=0) / muv, rtol=1e-4, atol=1e-10
    )
    return record


def comparison(name, solve, column, atmosphere, physics, irradiance, settings):
    start = perf_counter()
    value = solve().density
    first = perf_counter() - start
    warm = []
    for _ in range(settings["timing_runs"]):
        start = perf_counter()
        value = solve().density
        warm.append(perf_counter() - start)
    record = reference(
        column,
        atmosphere,
        physics,
        irradiance,
        **settings["reference"],
        runs=settings["timing_runs"],
    )
    other = np.asarray(record["radiance"])
    if not (
        value.shape == other.shape == column.grid.points.shape
        and np.all(np.isfinite(value))
        and np.all(np.isfinite(other))
    ):
        raise ValueError(f"{name}: invalid TOA spectra")
    residual = value - other
    relative = np.divide(100 * residual, other, out=np.full_like(other, np.nan), where=other != 0)
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True, layout="constrained")
    nm = 1e7 / column.grid.points
    axes[0].plot(nm, value, label="Orsia Next")
    axes[0].plot(nm, other, "--", label=f"SASKTRAN2 {record['sasktran2']}")
    axes[0].set(title=name, ylabel="TOA radiance¹")
    axes[0].legend()
    axes[1].plot(nm, residual)
    axes[1].set_ylabel("Next minus reference¹")
    axes[2].plot(nm, relative)
    axes[2].set(ylabel="Residual [%]", xlabel="Vacuum wavelength [nm]; ¹ W m⁻² sr⁻¹ (cm⁻¹)⁻¹")
    plt.show()
    return dict(
        next_radiance=value,
        reference=record,
        next_first_s=first,
        next_repeats_s=warm,
        max_absolute=np.abs(residual).max(),
        max_relative_pct=np.nanmax(np.abs(relative)),
    )
