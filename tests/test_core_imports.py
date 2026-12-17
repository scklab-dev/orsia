"""Check the free-threaded runtime after importing each installed workspace library."""

import subprocess
import sys

import pytest

_IMPORT_CHECK = """
import importlib
import os
import sys
import sysconfig
from types import ModuleType

assert sysconfig.get_config_var("Py_GIL_DISABLED") == 1, "Expected free-threaded CPython"
assert os.environ.get("PYTHON_GIL") != "0" and sys._xoptions.get("gil") != "0", (
    "Native-import GIL effects must remain observable; remove forced-off overrides"
)
assert not sys._is_gil_enabled(), "Expected the GIL to be disabled before import"
module = sys.argv[1]
loaded = importlib.import_module(module)
assert not sys._is_gil_enabled(), f"Importing {module} enabled the GIL"
if module == "orsia_registration":
    for forbidden in ("orsia_geometry", "orsia_instrument"):
        assert forbidden not in sys.modules
if module == "orsia_foundations":
    assert "orsia_foundations.covariance" not in sys.modules
    assert not hasattr(loaded, "Covariance")
    assert "orsia_foundations.execution" not in sys.modules
    assert "orsia_foundations.forwarddiff" not in sys.modules
    assert "orsia_foundations.native.forwarddiff_native" not in sys.modules
if module in ("orsia_foundations", "orsia_foundations.execution"):
    assert "threadpoolctl" not in sys.modules
    assert "scipy.linalg" not in sys.modules
if module == "orsia_foundations.forwarddiff":
    assert "orsia_foundations.native.forwarddiff_native" in sys.modules
    assert not hasattr(loaded, "FloatArray"), "Import FloatArray from orsia_foundations.precision"
if module == "orsia_instrument.selection":
    assert callable(loaded.select_measurements) and callable(loaded.select_components)
    for forbidden in ("orsia_scene", "orsia_inverse", "orsia_registration"):
        assert forbidden not in sys.modules
if module == "orsia_instrument":
    assert "orsia_instrument.selection" not in sys.modules
    assert "orsia_geometry" not in sys.modules
    assert "satkit" not in sys.modules
    expected = set((
        'AcquisitionPlan CollectionCycle Detector DetectorPlacement '
        'CentralDetectorProjection ScheduledRead DetectorSchedule EntranceOptics '
        'FabryPerotFilter FabryPerotOptics FieldWindow FilterBasedImager FilterMosaic '
        'FixedFilterOptics FocalPlaneArray GaussianPSF GenericCamera IdealPointImage '
        'InterferometerChannel InterferometerOutputPort LinearVariableFilter '
        'LinearVariableFilterOptics LinearOPD OPDStrip '
        'OpticalInstrument OpticalFilter OpticalPSF MultiChannelOptics '
        'PixelAddress PixelOpticalSupport ShutterSchedule SlitOptics '
        'SpectralCalibration SteppedOPD StripOPD TransmissionLaw '
        'TwoBeamOptics detector_projection gaussian_transmission '
        'lorentzian_transmission optical_response regular_frames '
    ).split())
    assert set(loaded.__all__) == expected
    assert {
        name for name, value in vars(loaded).items()
        if not name.startswith("_") and not isinstance(value, ModuleType)
    } == expected
    filters = importlib.import_module("orsia_instrument.filters")
    assert set(filters.__all__) == {
        "FabryPerotFilter", "FilterMosaic", "LinearVariableFilter", "OpticalFilter",
        "TransmissionLaw", "gaussian_transmission", "lorentzian_transmission",
    }
    for name in filters.__all__:
        assert getattr(filters, name) is getattr(loaded, name), name
if module.startswith("orsia_radiative"):
    for backend in ("orsia_atmosphere", "orsia_spectroscopy"):
        assert backend not in sys.modules, f"{module} eagerly loaded {backend}"
    for name in loaded.__all__:
        if name != "schwarzschild":
            assert getattr(loaded, name).__module__ == module
if module == "orsia_radiative":
    assert loaded.__all__ == ("schwarzschild",)
    assert "orsia_radiative._transfer" in sys.modules
    assert "orsia_radiative.solar" not in sys.modules
    assert "orsia_radiative.thermal" not in sys.modules
if module.startswith("orsia_scene"):
    assert "orsia_inverse" not in sys.modules
    if module not in ("orsia_scene.solar", "orsia_scene.surface"):
        assert "orsia_geometry" not in sys.modules
    assert "orsia_instrument" not in sys.modules
    assert "orsia_dispersion" not in sys.modules
if module.startswith("orsia_") and not module.startswith("orsia_data"):
    assert "orsia_data" not in sys.modules
if module == "orsia_data.acquisition":
    assert set(loaded.__all__) == {
        "atmosphere", "imagery", "orbits", "solar", "spectroscopy", "stac", "terrain", "transfer"
    }
if module == "orsia_data":
    assert not any(name.startswith(("download_", "search_")) for name in vars(loaded))
if module.startswith("orsia_data"):
    for namespace in ("orsia_data.acquisition", "orsia_data.products"):
        if not module.startswith(namespace):
            assert namespace not in sys.modules, f"{module} loaded {namespace}"
if module in (
    "orsia_data", "orsia_data.errors", "orsia_data.sources", "orsia_data.products"
) or module.startswith("orsia_data.acquisition"):
    for backend in (
        "numpy", "orsia_foundations", "rasterio", "PIL", "pyproj", "scipy", "hapi", "h5py",
        "h5netcdf", "eccodes", "cdsapi", "ecmwf.opendata", "stac_pydantic"
    ):
        assert backend not in sys.modules, f"{module} loaded optional backend {backend}"
quantity_interfaces = {
    "orsia_data.sources.atmosphere": (
        "PressureProfileSource CompositionSource SurfaceFieldSource "
        "ColumnOpticsSource AltitudeReferenceSource"
    ),
    "orsia_data.sources.reflectance": "BandMetadata SurfaceReflectanceBand",
    "orsia_data.sources.terrain": "ElevationSource ElevationWindow",
    "orsia_data.sources.orbits": "OrbitalElementSource OrbitCatalogue",
    "orsia_data.sources.solar": "SolarSource SolarSamples",
    "orsia_data.sources.spectroscopy": (
        "LineSource LineRequest LineCatalogue WaterContinuumSource WaterContinuum"
    ),
}
if module in quantity_interfaces:
    for name in quantity_interfaces[module].split():
        getattr(loaded, name)
    for backend in ("PIL", "h5netcdf", "h5py", "eccodes", "hapi", "scipy.io", "satkit"):
        assert backend not in sys.modules, f"{module} loaded {backend}"
geometry_exports = {
    "orsia_geometry.earth.ellipsoid": (
        "WGS84_FLATTENING WGS84_INVERSE_FLATTENING WGS84_SEMIAXES_M "
        "WGS84_SEMIMAJOR_AXIS_M WGS84_SEMIMINOR_AXIS_M intersect_ellipsoid"
    ),
    "orsia_geometry.earth.geodetic": "to_geocentric from_geocentric",
    "orsia_geometry.earth.projection": "project_orthographic",
    "orsia_geometry.earth.terrain": "ElevationGrid TerrainSurface",
    "orsia_geometry.earth.footprints": "FootprintSupport ProjectedFootprints",
    "orsia_geometry.orbit.elements": "SGP4MeanElements",
    "orsia_data.products.orbits": "read_orbital_elements parse_orbital_elements",
    "orsia_geometry.frames": "CartesianStates frame_rotations transform_states transform_rays",
    "orsia_geometry.orbital_data": "configure_orbital_data eop_coverage update_orbital_data",
    "orsia_geometry.orbit.ephemeris": "Ephemeris",
    "orsia_geometry.orbit.propagation.numerical": "NumericalPropagator",
    "orsia_geometry.orbit.propagation.sgp4": "SGP4Propagator",
    "orsia_geometry.geolocation.detector": (
        "DetectorLocations DetectorProjection detector_to_ground ground_to_detector"
    ),
    "orsia_geometry.geolocation.pose": "OpticalPoseModel OpticalMount",
    "orsia_geometry.geolocation.rays": "GroundLocations rays_to_ground",
    "orsia_geometry.geolocation.pushbroom": "ScanPlaneCrossings solve_scan_plane_crossing",
    "orsia_geometry.geolocation.status": "GeolocationStatus",
    "orsia_geometry.geolocation.travel": "ground_travel_clock projected_separation_m",
    "orsia_geometry.remap.contributions": "IdentifiedContribution IndexedContribution",
    "orsia_geometry.remap.raster": "Raster",
    "orsia_geometry.remap.status": "RemapStatus",
    "orsia_geometry.remap.grids.affine": "RasterGrid",
    "orsia_geometry.remap.grids.rectilinear": "LocalRectilinearGrid GridCell",
    "orsia_geometry.remap.image.geolocated": "GeolocatedImage2D GeolocatedImage3D",
    "orsia_geometry.remap.image.resampling": (
        "ImageSamples ImageStencils ProjectedInterpolator resample_geolocated_image "
        "sample_on_reference"
    ),
    "orsia_geometry.remap.footprints.gridding": (
        "ValuesWithFootprints CellStencils grid_by_footprint_overlap"
    ),
    "orsia_geometry.remap.footprints.overlap": "OverlapStencil footprint_overlap_stencil",
}
for name in geometry_exports.get(module, "").split():
    getattr(loaded, name)
if module == "orsia_geometry":
    assert not [name for name in vars(loaded) if not name.startswith("_")]
    assert "orsia_instrument" not in sys.modules
if (
    module in (
        "orsia_geometry",
        "orsia_geometry.orbital_data",
        "orsia_geometry.orbit.elements",
        "orsia_geometry.orbit.ephemeris",
        "orsia_data.products.orbits",
        "orsia_geometry.orbit.propagation",
        "orsia_geometry.orbit.propagation.numerical",
        "orsia_geometry.orbit.propagation.sgp4",
    )
    or module.startswith(("orsia_geometry.remap", "orsia_geometry.earth"))
):
    assert "satkit" not in sys.modules, f"{module} loaded the orbital backend"
if module in ("orsia_geometry.orbit.ephemeris", "orsia_geometry.orbit.propagation"):
    assert not any(name.startswith("orsia_geometry.orbit.propagation.") for name in sys.modules)
if module == "orsia_geometry.orbit.propagation.sgp4":
    assert loaded.__all__ == ["SGP4Propagator"]
if module == "orsia_geometry.orbit.propagation.numerical":
    from datetime import UTC, datetime
    from orsia_foundations.time import TimeInterval

    assert loaded.__all__ == ["NumericalPropagator"]
    arc = TimeInterval(datetime(2026, 1, 1, tzinfo=UTC), 0, 60)
    assert loaded.NumericalPropagator.required_eop_interval(arc).stop_s == 7620
    assert "satkit" not in sys.modules
if module == "orsia_geometry.remap.footprints.overlap":
    assert "orsia_geometry.remap.footprints.gridding" not in sys.modules
if module.startswith("orsia_geometry.remap"):
    assert "orsia_geometry.geolocation" not in sys.modules
    assert "orsia_geometry.orbit" not in sys.modules
if module in ("orsia_geometry.remap", "orsia_geometry.remap.image"):
    assert not [name for name in vars(loaded) if not name.startswith("_")]
if module == "orsia_geometry.remap.image.geolocated":
    assert "orsia_geometry.remap.image.resampling" not in sys.modules
    assert "orsia_geometry.remap.image.coordinates" not in sys.modules
    assert "pyproj" not in sys.modules
    assert "shapely" not in sys.modules
if module.startswith("orsia_geometry.geolocation"):
    assert "satkit" not in sys.modules
    assert "orsia_instrument" not in sys.modules
if module in (
    "orsia_geometry.geolocation.pose",
    "orsia_geometry.geolocation.rays",
    "orsia_geometry.geolocation.travel",
):
    assert "orsia_geometry.geolocation.detector" not in sys.modules
if module in ("orsia_atmosphere", "orsia_atmosphere.composition"):
    assert "orsia_data.products.atmosphere" not in sys.modules, "The core must not load readers"
if module.startswith(("orsia_atmosphere", "orsia_data.products.atmosphere")):
    for backend in ("h5netcdf", "h5py", "eccodes"):
        assert backend not in sys.modules, f"{module} loaded optional backend {backend}"
if module == "orsia_spectroscopy":
    expected = {
        "LineSpectroscopy", "WaterContinuumReference", "evaluate_line_cross_sections",
        "evaluate_mt_ckd_water_continuum",
    }
    assert set(loaded.__all__) == expected
    assert {
        name for name, value in vars(loaded).items()
        if not name.startswith("_") and not isinstance(value, ModuleType)
    } == expected
    for submodule in ("collections", "readers", "tips"):
        assert f"{module}.{submodule}" not in sys.modules, f"{module} loaded {submodule}"
if module.startswith(("orsia_spectroscopy", "orsia_data.products.spectroscopy")):
    assert "hapi" not in sys.modules, f"{module} loaded the optional HAPI backend"
    assert "scipy" not in sys.modules, f"{module} loaded SciPy before an operation needed it"
if module == "orsia_foundations.covariance":
    for downstream in ("orsia_instrument", "orsia_registration", "orsia_inverse"):
        assert downstream not in sys.modules, f"{module} loaded {downstream}"
if module.startswith("orsia_dispersion"):
    for downstream in ("orsia_geometry", "orsia_scene", "orsia_instrument", "orsia_radiative"):
        assert downstream not in sys.modules, f"{module} loaded {downstream}"
if module.startswith("orsia_inverse"):
    for downstream in ("orsia_geometry", "orsia_instrument", "orsia_scene"):
        assert downstream not in sys.modules, f"{module} loaded {downstream}"
"""


@pytest.mark.parametrize(
    "module",
    [
        "orsia_foundations",
        "orsia_foundations.covariance",
        "orsia_foundations.execution",
        "orsia_foundations.forwarddiff",
        "orsia_foundations.native.forwarddiff_native",
        "orsia_atmosphere",
        "orsia_atmosphere.composition",
        "orsia_data",
        "orsia_data.errors",
        "orsia_data.sources",
        "orsia_data.sources.atmosphere",
        "orsia_data.sources.orbits",
        "orsia_data.sources.reflectance",
        "orsia_data.sources.solar",
        "orsia_data.sources.spectroscopy",
        "orsia_data.sources.terrain",
        "orsia_data.acquisition",
        "orsia_data.acquisition.stac",
        "orsia_data.products",
        "orsia_data.products.atmosphere",
        "orsia_data.products.orbits",
        "orsia_data.products.spectroscopy",
        "orsia_data.products.lisird",
        "orsia_data.products.copernicus_dem",
        "orsia_data.products.sentinel2",
        "orsia_geometry",
        "orsia_geometry.earth.geodetic",
        "orsia_geometry.earth.projection",
        "orsia_geometry.earth.ellipsoid",
        "orsia_geometry.earth.terrain",
        "orsia_geometry.earth.footprints",
        "orsia_geometry.orbit.elements",
        "orsia_geometry.frames",
        "orsia_geometry.orbital_data",
        "orsia_geometry.orbit.ephemeris",
        "orsia_geometry.orbit.propagation",
        "orsia_geometry.orbit.propagation.numerical",
        "orsia_geometry.orbit.propagation.sgp4",
        "orsia_geometry.geolocation.detector",
        "orsia_geometry.geolocation.pushbroom",
        "orsia_geometry.geolocation.pose",
        "orsia_geometry.geolocation.paths",
        "orsia_geometry.geolocation.rays",
        "orsia_geometry.geolocation.status",
        "orsia_geometry.geolocation.travel",
        "orsia_geometry.remap",
        "orsia_geometry.remap.contributions",
        "orsia_geometry.remap.raster",
        "orsia_geometry.remap.status",
        "orsia_geometry.remap.grids.affine",
        "orsia_geometry.remap.grids.rectilinear",
        "orsia_geometry.remap.image",
        "orsia_geometry.remap.image.geolocated",
        "orsia_geometry.remap.image.resampling",
        "orsia_geometry.remap.footprints.gridding",
        "orsia_geometry.remap.footprints.overlap",
        "orsia_dispersion",
        "orsia_dispersion.evaluation",
        "orsia_dispersion.puffs.population",
        "orsia_instrument",
        "orsia_instrument.level1.calibration",
        "orsia_instrument.acquisition.reads",
        "orsia_instrument.selection",
        "orsia_inverse",
        "orsia_inverse.fit",
        "orsia_inverse.information",
        "orsia_inverse.model",
        "orsia_registration",
        "orsia_registration.views",
        "orsia_radiative",
        "orsia_radiative.absorption",
        "orsia_radiative.aerosol",
        "orsia_radiative.column",
        "orsia_radiative.extinction",
        "orsia_radiative.irradiance",
        "orsia_radiative.paths",
        "orsia_radiative.preparation",
        "orsia_radiative.scattering",
        "orsia_radiative.solar",
        "orsia_radiative.thermal",
        "orsia_scene",
        "orsia_scene.radiance",
        "orsia_scene.direct",
        "orsia_scene.solar",
        "orsia_scene.surface",
        "orsia_spectroscopy",
        "orsia_inverse.blocks",
        "orsia_inverse.consolidation",
        "hapi",
        "satkit",
        "scipy.io",
        "scipy.constants",
        "stac_pydantic.api",
        "h5py",
        "h5netcdf",
        "eccodes",
        "shapely",
    ],
)
def test_library_preserves_free_threading(module: str):
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_CHECK, module], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
