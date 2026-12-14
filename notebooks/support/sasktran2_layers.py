"""Process-isolated SASKTRAN2 worker in the notebook environment (no Orsia imports).

Input arrays are bottom-to-top layer quantities, cm-1 coordinates and radiance
or irradiance densities per cm-1. Thin interface ramps approximate discontinuous
layers; their width decreases with cells. This is a comparison adapter, not truth.
"""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np


def calculate(path: Path, *, cells: int, streams: int, runs: int = 3) -> dict:
    """Solve materialized shared layers; never acquire data or install packages."""
    import sasktran2 as sk

    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    edges = arrays["height_m"]
    widths = np.diff(edges)
    # Keep constant interiors and symmetric, narrow interface ramps.
    nodes = np.concatenate(
        [
            np.linspace(a + d / (cells * 10000), b - d / (cells * 10000), cells)
            for a, b, d in zip(edges[:-1], edges[1:], widths, strict=True)
        ]
    )
    nodes = np.concatenate(([edges[0]], nodes, [edges[-1]]))
    layer = np.clip(np.searchsorted(edges, nodes, side="right") - 1, 0, len(widths) - 1)
    axis = arrays["wavenumbers_cm1"]
    thermal = bool(arrays["thermal"])
    config = sk.Config()
    config.num_threads = 1
    config.num_stokes = 1
    config.num_sza = 1
    config.num_streams = streams
    config.num_singlescatter_moments = streams
    config.delta_m_scaling = False
    config.output_los_optical_depth = True
    config.single_scatter_source = (
        sk.SingleScatterSource.NoSource if thermal else sk.SingleScatterSource.Exact
    )
    config.multiple_scatter_source = (
        sk.MultipleScatterSource.NoSource if thermal else sk.MultipleScatterSource.DiscreteOrdinates
    )
    if thermal:
        config.emission_source = sk.EmissionSource.Standard
    mu0, muv = float(arrays["mu0"]), float(arrays["muv"])
    geometry = sk.Geometry1D(
        mu0,
        0.0,
        6372000.0,
        nodes,
        sk.InterpolationMethod.LinearInterpolation,
        sk.GeometryType.PlaneParallel,
    )
    viewing = sk.ViewingGeometry()
    viewing.add_ray(
        sk.GroundViewingSolar(
            cos_sza=mu0,
            relative_azimuth=np.deg2rad(float(arrays["incoming_azimuth_deg"])),
            cos_viewing_zenith=muv,
            observer_altitude_m=edges[-1] + 1.0,
        )
    )
    atmosphere = sk.Atmosphere(
        geometry, config, wavelengths_nm=1e7 / axis, calculate_derivatives=False
    )
    absorption = arrays["absorption_depth"]
    rayleigh = arrays["rayleigh_depth"]
    aerosol_extinction = arrays.get("aerosol_extinction_depth", np.zeros_like(absorption))
    aerosol_scattering = arrays.get("aerosol_scattering_depth", np.zeros_like(absorption))
    aerosol_asymmetry = arrays.get("aerosol_asymmetry", np.zeros_like(absorption))
    scattering = rayleigh + aerosol_scattering
    if thermal and (np.any(scattering) or np.any(aerosol_extinction)):
        raise ValueError("This notebook's thermal control excludes scattering and aerosols")
    total = absorption + rayleigh + aerosol_extinction
    atmosphere.storage.total_extinction[:] = (total / widths[:, None])[layer]
    atmosphere.storage.ssa[:] = np.divide(
        scattering, total, out=np.zeros_like(total), where=total > 0
    )[layer]
    atmosphere.storage.leg_coeff[:] = scattering_legendre_coefficients(
        rayleigh,
        aerosol_scattering,
        aerosol_asymmetry,
        moments=atmosphere.storage.leg_coeff.shape[0],
    )[:, layer, :]
    # Solar storage is a numeric normalization; supply per-nm density here.
    jacobian = 1e7 / axis**2
    atmosphere.storage.solar_irradiance[:] = arrays["irradiance"] / jacobian
    atmosphere.surface.albedo[:] = arrays["albedo"]
    reflected_boundary = np.zeros_like(axis)
    if thermal:
        atmosphere.temperature_k = arrays["temperature_k"][layer]
        sk.constituent.ThermalEmission().add_to_atmosphere(atmosphere)
        sk.constituent.SurfaceThermalEmission(
            temperature_k=float(arrays["surface_temperature_k"]),
            emissivity=arrays["emissivity"],
        ).add_to_atmosphere(atmosphere)
        # NoSource thermal transport does not reflect atmospheric emission.
        # Supply the Lambertian boundary explicitly, independently of Orsia.
        # This is absorption-only LTE with no incident radiation at the top.
        reflected_boundary = thermal_reflected_boundary(arrays)
        atmosphere.surface.emission[:] += reflected_boundary / jacobian
    if runs < 1:
        raise ValueError("runs must be >= 1")
    engine = sk.Engine(config, geometry, viewing)
    start = perf_counter()
    result = engine.calculate_radiance(atmosphere)
    first_seconds = perf_counter() - start
    seconds = []
    for _ in range(runs):
        start = perf_counter()
        result = engine.calculate_radiance(atmosphere)
        seconds.append(perf_counter() - start)

    return {
        "timing": {
            "first_seconds": first_seconds,
            "seconds": seconds,
            "median_seconds": float(np.median(seconds)),
            "scope": (
                "calculate_radiance; prepared atmosphere and reused engine; "
                "excludes thermal boundary adapter"
            ),
        },
        "radiance": (result["radiance"].values.ravel() * jacobian).tolist(),
        "los_optical_depth": result["los_optical_depth"].values.ravel().tolist(),
        "cells": cells,
        "streams": streams,
        "sasktran2": version("sasktran2"),
        "python": sys.version,
        "gil_enabled": sys._is_gil_enabled(),
        "thermal_surface_coupling": "explicit_lambertian_boundary" if thermal else "native_solar",
        "reflected_boundary_radiance": reflected_boundary.tolist() if thermal else None,
    }


def scattering_legendre_coefficients(
    rayleigh_depth, aerosol_scattering_depth, asymmetry, *, moments
):
    """Mix scalar Rayleigh/HG phase coefficients by scattering optical depth.

    Args:
        rayleigh_depth: Dimensionless (layer, point) Rayleigh scattering depths.
        aerosol_scattering_depth: Dimensionless (layer, point) aerosol scattering depths.
        asymmetry: Dimensionless (layer, point) HG asymmetry coefficients.
        moments: Number of retained Legendre coefficients, including order zero.

    Returns:
        Owned (moment, layer, point) coefficients for P(mu) = sum(a_l P_l(mu)).
        HG coefficients are (2*l+1)*g**l; Rayleigh has a_0=1 and a_2=0.5.
        Mixtures have a_0=1 and use scattering weights, excluding absorption.
        Zero-scattering entries retain the previous Rayleigh convention.
    """
    order = np.arange(moments)[:, None, None]
    rayleigh_coefficients = np.zeros((moments, 1, 1), dtype=np.float64)
    rayleigh_coefficients[0] = 1.0
    if moments > 2:
        rayleigh_coefficients[2] = 0.5
    total_scattering = rayleigh_depth + aerosol_scattering_depth
    weighted = (
        rayleigh_coefficients * rayleigh_depth[None, :, :]
        + (2 * order + 1) * asymmetry[None, :, :] ** order * aerosol_scattering_depth[None, :, :]
    )
    coefficients = np.broadcast_to(rayleigh_coefficients, weighted.shape).copy()
    np.divide(
        weighted,
        total_scattering[None, :, :],
        out=coefficients,
        where=total_scattering[None, :, :] > 0,
    )
    coefficients[0] = 1.0
    return coefficients


def thermal_reflected_boundary(
    arrays: dict, *, angular_order: int = 128
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
    """Reflected downward LTE radiance at ground, W m-2 sr-1 per cm-1.

    Independent Gauss-Legendre hemispheric integration of shared constant
    layers, bottom to top. The returned owned array is a boundary source,
    not a TOA correction: SASKTRAN2 propagates it through the atmosphere.
    Only valid for absorption-only transport and a Lambertian surface.
    """
    axis = arrays["wavenumbers_cm1"]
    tau = arrays["absorption_depth"]
    temperature = arrays["temperature_k"]
    frequency = 100 * 299792458.0 * axis
    planck = (
        2
        * 6.62607015e-34
        * frequency[None, :] ** 3
        / 299792458.0**2
        / np.expm1(6.62607015e-34 * frequency[None, :] / (1.380649e-23 * temperature[:, None]))
        * 100
        * 299792458.0
    )
    nodes, weights = np.polynomial.legendre.leggauss(angular_order)
    mu, weights = (nodes + 1) / 2, weights / 2
    downward = np.zeros((angular_order, len(axis)), dtype=np.float64)
    for depth, source in zip(tau[::-1], planck[::-1], strict=True):
        transmission = np.exp(-depth[None, :] / mu[:, None])
        downward = downward * transmission + source * (-np.expm1(-depth[None, :] / mu[:, None]))
    return 2 * arrays["albedo"] * np.sum(weights[:, None] * mu[:, None] * downward, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--streams", type=int, required=True)
    parser.add_argument("--runs", type=int, required=True)
    args = parser.parse_args()
    if args.cells < 2 or args.streams < 4 or args.streams % 2 or args.runs < 1:
        parser.error("cells >= 2, even streams >= 4 and runs >= 1 required")
    print(
        json.dumps(
            calculate(args.input, cells=args.cells, streams=args.streams, runs=args.runs),
            allow_nan=False,
        )
    )
