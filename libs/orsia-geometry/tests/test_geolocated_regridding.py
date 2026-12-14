"""Check inverse source support and retained interpolation on target pixel centres."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from pyproj import Transformer
from pyproj.exceptions import ProjError
from scipy.interpolate import LinearNDInterpolator

from orsia_geometry.remap.grids.affine import RasterGrid, raster_cell_indexer
from orsia_geometry.remap.image.geolocated import GeolocatedImage2D, GeolocatedImage3D
from orsia_geometry.remap.image.resampling import resample_geolocated_image, sample_on_reference
from orsia_geometry.remap.status import RemapStatus


def _image(lon, lat, *, values=None, valid=None, geolocation_valid=None):
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    return GeolocatedImage3D(
        values=np.zeros(lon.shape, dtype=np.float32) if values is None else values,
        valid=np.ones(lon.shape, dtype=np.bool_) if valid is None else valid,
        quantity="temperature",
        unit="K",
        longitude_rad=lon,
        latitude_rad=lat,
        altitude_m=np.full(lon.shape, 57, dtype=np.float32),
        vertical_reference="EGM2008 geoid",
        geolocation_valid=(
            np.ones(lon.shape, dtype=np.bool_) if geolocation_valid is None else geolocation_valid
        ),
    )


def _point(lon_deg, lat_deg):
    return RasterGrid("EPSG:4326", (1, 0, lon_deg - 0.5, 0, 1, lat_deg - 0.5), (1, 1))


def test_rotated_projected_grid_and_retained_terms():
    grid = RasterGrid("EPSG:3857", (10, 4, -11, 3, -20, 200), (2, 3))
    earth_radius = 6378137.0
    rows, cols = np.indices((3, 3), dtype=np.float64)
    values = np.asarray(20 * rows + 4 - 2 * cols, dtype=np.float32)
    image = _image((20 * cols - 10) / earth_radius, 100 * rows / earth_radius, values=values)
    raster, stencils = resample_geolocated_image(
        image, grid, with_stencils=True, target_batch_size=4
    )
    reference, reference_stencils = resample_geolocated_image(image, grid, with_stencils=True)
    without_stencils = resample_geolocated_image(image, grid, target_batch_size=4)
    assert raster.values.dtype == values.dtype
    np.testing.assert_array_equal(raster.status, RemapStatus.OK)
    for other in (reference, without_stencils):
        np.testing.assert_array_equal(other.values, raster.values)
        np.testing.assert_array_equal(other.status, raster.status)
    for pixel, x, y in zip(
        np.ndindex(grid.shape),
        [-4, 6, 16, 0, 10, 20],
        [191.5, 194.5, 197.5, 171.5, 174.5, 177.5],
        strict=True,
    ):
        r = (earth_radius / 100) * np.arctan(np.sinh(y / earth_radius))
        c = (x + 10) / 20
        assert raster.values[pixel] == pytest.approx(np.float32(20 * r + 4 - 2 * c), abs=1e-9)
        terms = stencils.contributors(*pixel)
        assert terms == reference_stencils.contributors(*pixel)
        assert all(t.overlap_m2 is None and t.coefficient > 0 for t in terms)
        assert sum(t.coefficient for t in terms) == pytest.approx(1.0)
        expected = np.float32(
            sum(float(values.flat[t.source_index]) * t.coefficient for t in terms)
        )
        assert raster.values[pixel] == expected
    assert (raster.quantity, raster.unit) == ("temperature", "K")
    assert not raster.values.flags.writeable and not raster.status.flags.writeable
    with pytest.raises(IndexError):
        stencils.contributors(-1, 0)


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_resampling_requires_a_positive_integer_batch_size(batch_size):
    with pytest.raises(ValueError, match="target_batch_size must be a positive Python integer"):
        resample_geolocated_image(_image([[0]], [[0]]), _point(0, 0), target_batch_size=batch_size)


def test_curved_coordinate_table_gives_same_result_without_altitude():
    image = _image(
        np.deg2rad([[10.0, 12.0], [10.5, 13.5]]),
        np.deg2rad([[20.0, 20.25], [22.0, 23.25]]),
        values=np.array([[5.0, 20.0], [-4.0, 32.0]], dtype=np.float64),
    )
    # The bilinear from_geocentric surface has these WGS84 angles at (row, column)=(1/4, 3/8).
    weights = np.array([30, 18, 10, 6], dtype=np.float64) / 64
    lon_deg, lat_deg = 10 + 0.5 * 0.25 + 2.25 * 0.375, 20 + 2 * 0.25 + 0.5 * 0.375
    grid = _point(lon_deg, lat_deg)
    raster, stencils = resample_geolocated_image(image, grid, with_stencils=True)
    assert raster.status.item() == RemapStatus.OK
    assert raster.values.item() == pytest.approx(weights @ image.values.ravel(), abs=1e-11)
    np.testing.assert_allclose(
        [t.coefficient for t in stencils.contributors(0, 0)], weights, atol=1e-12
    )
    horizontal = GeolocatedImage2D(
        values=image.values,
        valid=image.valid,
        quantity=image.quantity,
        unit=image.unit,
        latitude_rad=image.latitude_rad,
        longitude_rad=image.longitude_rad,
        geolocation_valid=image.geolocation_valid,
    )
    horizontal_raster, horizontal_stencils = resample_geolocated_image(
        horizontal, grid, with_stencils=True
    )
    assert horizontal_raster.values.dtype == raster.values.dtype
    np.testing.assert_array_equal(horizontal_raster.values, raster.values)
    np.testing.assert_array_equal(horizontal_raster.status, raster.status)
    assert horizontal_stencils.contributors(0, 0) == stencils.contributors(0, 0)


def test_bilinear_rounds_only_after_double_precision_weighting():
    values = np.array([[1.0, -1.0]], dtype=np.float32)
    image = _image(np.deg2rad([[0.0, 1.0]]), np.zeros((1, 2), dtype=np.float64), values=values)
    grid = _point(0.50000001, 0)
    narrow = resample_geolocated_image(image, grid)
    wide = resample_geolocated_image(replace(image, values=values.astype(np.float64)), grid)
    assert wide.values.dtype == np.dtype(np.float64)
    assert narrow.values.dtype == np.dtype(np.float32)
    assert wide.values.item() == pytest.approx(-2e-8, abs=1e-14)
    np.testing.assert_array_equal(narrow.values, wide.values.astype(np.float32))


def test_strict_radiometric_validity_and_no_extrapolation():
    image = _image(
        np.deg2rad([[0.0, 1.0, 2.0]]),
        np.zeros((1, 3), dtype=np.float64),
        values=np.array([[9.0, np.nan, -4.0]], dtype=np.float64),
        valid=np.array([[True, False, True]]),
    )
    grid = RasterGrid("EPSG:4326", (0.5, 0, -0.25, 0, 1, -0.5), (1, 6))
    raster, stencils = resample_geolocated_image(image, grid, with_stencils=True)
    assert raster.status.tolist() == [
        [
            RemapStatus.OK,
            RemapStatus.INVALID_SAMPLE,
            RemapStatus.INVALID_SAMPLE,
            RemapStatus.INVALID_SAMPLE,
            RemapStatus.OK,
            RemapStatus.OUT_OF_FIELD,
        ]
    ]
    np.testing.assert_array_equal(raster.values, [[9, np.nan, np.nan, np.nan, -4, np.nan]])
    assert [(t.source_index, t.coefficient) for t in stencils.contributors(0, 0)] == [(0, 1)]
    assert stencils.contributors(0, 1) == stencils.contributors(0, 5) == ()
    assert (
        resample_geolocated_image(image, _point(0, 95)).status.item() == RemapStatus.INDETERMINATE
    )
    assert (
        resample_geolocated_image(image, _point(0, 90)).status.item() == RemapStatus.INDETERMINATE
    )


def test_native_nearest_uses_only_the_chosen_value():
    image = _image(
        np.deg2rad([[0.0, 1.0]]),
        np.zeros((1, 2), dtype=np.float64),
        values=np.array([[7, np.nan]], dtype=np.float32),
        valid=np.array([[True, False]]),
    )
    grid = RasterGrid("EPSG:4326", (0.5, 0, 0, 0, 1, -0.5), (1, 3))
    raster, stencils = resample_geolocated_image(
        image, grid, method="nearest", with_stencils=True, target_batch_size=1
    )
    np.testing.assert_array_equal(raster.values, [[7, np.nan, np.nan]])
    np.testing.assert_array_equal(
        raster.status, [[RemapStatus.OK, RemapStatus.INVALID_SAMPLE, RemapStatus.OUT_OF_FIELD]]
    )
    assert [(t.source_index, t.coefficient) for t in stencils.contributors(0, 0)] == [(0, 1)]
    assert stencils.contributors(0, 1) == stencils.contributors(0, 2) == ()
    assert resample_geolocated_image(image, grid).status[0, 0] == RemapStatus.INVALID_SAMPLE


def test_reference_sampling_uses_coordinates_directly_and_retains_applied_terms():
    values = np.array([[10, 20], [30, 50]], dtype=np.float32)
    rc = np.array([[[0.25, 0.5], [np.nan, 0], [1.01, 0]]], dtype=np.float32)
    valid = np.ones(values.shape, dtype=np.bool_)
    bilinear = sample_on_reference(values, valid, rc, with_stencils=True)
    nearest = sample_on_reference(values, valid, rc, method="nearest")
    np.testing.assert_array_equal(bilinear.values, [[21.25, np.nan, np.nan]])
    np.testing.assert_array_equal(nearest.values, [[20, np.nan, np.nan]])
    np.testing.assert_array_equal(nearest.status, bilinear.status)
    np.testing.assert_array_equal(
        bilinear.status, [[RemapStatus.OK, RemapStatus.INDETERMINATE, RemapStatus.OUT_OF_FIELD]]
    )
    assert bilinear.values.dtype == values.dtype and not bilinear.values.flags.writeable
    assert nearest.stencils is None and bilinear.stencils is not None
    terms = bilinear.stencils.contributors(0, 0)
    assert [t.source_index for t in terms] == [0, 1, 2, 3]
    assert [t.coefficient for t in terms] == [0.375, 0.375, 0.125, 0.125]
    assert bilinear.stencils.contributors(0, 1) == ()
    with pytest.raises(ValueError, match="Boolean mask"):
        sample_on_reference(values, valid[:1], rc)
    values[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        sample_on_reference(values, valid, rc)


def test_user_interpolator_receives_projected_source_and_target_centres():
    radius = 6378137.0
    lat = np.arctan(np.sinh(np.array([[0, 0], [100, 100]], dtype=np.float64) / radius))
    lon = np.array([[0, 100], [0, 100]], dtype=np.float64) / radius
    image = _image(
        lon,
        lat,
        values=np.array([[1, 3], [5, 900]], dtype=np.float32),
        valid=np.array([[True, True], [True, False]]),
    )
    grid = RasterGrid("EPSG:3857", (40, 4, 3, 10, 20, 10), (1, 3))
    batches = []

    def factory(source_xy, values, valid):
        np.testing.assert_allclose(source_xy, [[[0, 0], [100, 0]], [[0, 100], [100, 100]]])
        np.testing.assert_array_equal(valid, [[True, True], [True, False]])
        assert all(not a.flags.writeable for a in (source_xy, values, valid))
        interpolator = LinearNDInterpolator(source_xy[valid], values[valid])

        def evaluate(target_xy):
            batches.append(target_xy)
            return interpolator(target_xy)

        return evaluate

    raster = resample_geolocated_image(image, grid, method=factory, target_batch_size=2)
    np.testing.assert_array_equal(np.concatenate(batches), [[25, 25], [65, 35], [105, 45]])
    assert [len(batch) for batch in batches] == [2, 1]
    np.testing.assert_array_equal(raster.values, np.array([[2.5, 3.7, np.nan]], dtype=np.float32))
    np.testing.assert_array_equal(
        raster.status, [[RemapStatus.OK, RemapStatus.OK, RemapStatus.OUT_OF_FIELD]]
    )
    with pytest.raises(ValueError, match="does not provide interpolation stencils"):
        resample_geolocated_image(image, grid, method=factory, with_stencils=True)  # type: ignore


def test_geographic_raster_lookup_resolves_native_longitude_branch():
    grid = RasterGrid("EPSG:4326", (1, 0, 170, 0, 1, -0.5), (1, 20))
    lookup = raster_cell_indexer(grid)
    for longitude in (185.5, -174.5, -534.5):
        assert lookup(0, np.deg2rad(longitude)) == (0, 15)
    for longitude in (190, -170):
        assert lookup(0, np.deg2rad(longitude)) is None
    assert lookup(0, 0) is None
    assert lookup(np.deg2rad(1), np.deg2rad(-174.5)) is None

    # A grid covering more than one turn retains the input branch when it fits.
    repeated = raster_cell_indexer(RasterGrid("EPSG:4326", (10, 0, -180, 0, 1, -0.5), (1, 40)))
    assert repeated(0, np.deg2rad(185.5)) == (0, 36)
    assert repeated(0, np.deg2rad(-174.5)) == (0, 0)
    # The equivalent x nearest the whole grid's centre would miss the slanted row.
    slanted = raster_cell_indexer(RasterGrid("EPSG:4326", (360, 0, 170, 20, 1, 0), (1, 3)))
    assert slanted(np.deg2rad(50.5), np.deg2rad(-10)) == (0, 2)


def test_geographic_raster_branch_uses_native_grads_and_full_affine():
    crs = "EPSG:4807"  # NTF (Paris), in grads rather than degrees.
    longitude, latitude = -174.5, 30.0
    to_native = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = to_native.transform(longitude, latitude)
    # Match the centre of (1, 3) on the equivalent longitude branch.
    grid = RasterGrid(crs, (2, 1, x + 400 - 8.5, 1, -2, y - 0.5), (3, 5))
    lookup = raster_cell_indexer(grid)
    for equivalent in (longitude, longitude + 3 * 360):
        assert lookup(np.deg2rad(latitude), np.deg2rad(equivalent)) == (1, 3)


def test_projected_interpolator_uses_geographic_grid_branch_beyond_edges():
    grid = RasterGrid("EPSG:4326", (10, 0, 170, 0, 1, -0.5), (1, 2))
    image = _image(
        np.deg2rad([[169, -169], [169, 191]]),
        np.deg2rad([[-1, -1], [1, 1]]),
        values=np.array([[0, 22], [0, 22]], dtype=np.float64),
    )

    def factory(source_xy, values, valid):
        np.testing.assert_allclose(source_xy, [[[169, -1], [191, -1]], [[169, 1], [191, 1]]])
        return LinearNDInterpolator(source_xy[valid], values[valid])

    raster = resample_geolocated_image(image, grid, method=factory)
    np.testing.assert_array_equal(raster.status, RemapStatus.OK)
    np.testing.assert_allclose(raster.values, [[6, 16]])


def test_projected_interpolation_enforces_result_contract():
    image = _image([[0]], [[0]])
    grid = _point(0, 0)

    def invalid_result(*_):
        return lambda positions: np.full(len(positions), np.inf, dtype=np.float64)

    with pytest.raises(ValueError, match="one float or NaN"):
        resample_geolocated_image(image, grid, method=invalid_result)
    unusable = replace(image, geolocation_valid=np.array([[False]]))
    raster = resample_geolocated_image(unusable, grid, method=invalid_result)
    assert raster.status.item() == RemapStatus.OUT_OF_FIELD


def test_local_projection_domain_failure_preserves_valid_centres(monkeypatch):
    from_crs = Transformer.from_crs
    builds = []

    def prepare(*args, **kwargs):
        builds.append(kwargs)
        return from_crs(*args, **kwargs)

    monkeypatch.setattr(Transformer, "from_crs", prepare)
    grid = RasterGrid(
        "+proj=ortho +datum=WGS84 +lat_0=0 +lon_0=0", (6_400_000, 0, -3_200_000, 0, 1, -0.5), (1, 2)
    )
    assert not builds
    image = _image([[0]], [[0]])
    raster = resample_geolocated_image(image, grid, target_batch_size=1)
    assert builds == [{"always_xy": True, "allow_ballpark": False, "only_best": True}]
    np.testing.assert_array_equal(raster.status, [[RemapStatus.OK, RemapStatus.INDETERMINATE]])
    np.testing.assert_array_equal(raster.values, [[0, np.nan]])


@pytest.mark.parametrize("batch_size", [1, 2])
def test_missing_proj_grid_is_not_hidden_by_a_local_projection_failure(monkeypatch, batch_size):
    def transform(self, x, y, *, errcheck=False):
        if not errcheck:
            return [np.inf] * len(x), [np.inf] * len(y)
        if x == 0:
            raise ProjError("transform error: Point outside of projection domain")
        raise ProjError("transform error: Grid uk_os_OSTN15_NTv2_OSGBtoETRS.tif is not available")

    grid = RasterGrid("EPSG:27700", (1, 0, -0.5, 0, 1, -0.5), (1, 2))
    monkeypatch.setattr(Transformer, "transform", transform)
    with pytest.raises(ValueError, match=r"EPSG:27700.*uk_os_OSTN15_NTv2_OSGBtoETRS\.tif") as exc:
        resample_geolocated_image(_image([[0]], [[0]]), grid, target_batch_size=batch_size)
    assert isinstance(exc.value.__cause__, ProjError)


def test_geolocation_hole_does_not_bridge_even_with_valid_radiometry():
    lat, lon = np.indices((3, 3), dtype=np.float64)
    geo_valid = np.ones((3, 3), dtype=np.bool_)
    geo_valid[1, 1] = False
    lon[1, 1] = np.inf  # Invalid input coordinates do not enter the index.
    source = _image(np.deg2rad(lon), np.deg2rad(lat), geolocation_valid=geo_valid)
    assert resample_geolocated_image(source, _point(1, 1)).status.item() == RemapStatus.OUT_OF_FIELD
    assert (
        resample_geolocated_image(source, _point(0.5, 0.5)).status.item()
        == RemapStatus.OUT_OF_FIELD
    )
    assert resample_geolocated_image(source, _point(0.5, 0)).status.item() == RemapStatus.OK
    assert resample_geolocated_image(source, _point(0, 0.5)).status.item() == RemapStatus.OK
    isolated = _image(np.zeros((1, 1), dtype=np.float64), np.zeros((1, 1), dtype=np.float64))
    assert resample_geolocated_image(isolated, _point(0, 0)).status.item() == RemapStatus.OK
    assert (
        resample_geolocated_image(isolated, _point(0, 0.001)).status.item()
        == RemapStatus.OUT_OF_FIELD
    )
    empty = replace(isolated, geolocation_valid=np.array([[False]]))
    assert resample_geolocated_image(empty, _point(0, 0)).status.item() == RemapStatus.OUT_OF_FIELD


def test_antimeridian_and_shared_native_edges_are_not_ambiguous():
    image = _image(
        np.deg2rad([[179.0, 180.0, -179.0], [179.0, 180.0, -179.0]]),
        np.deg2rad([[10.0, 10.0, 10.0], [11.0, 11.0, 11.0]]),
        values=np.array([[0, 10, 20], [20, 30, 40]], dtype=np.float32),
    )
    for lon, expected in ((179.5, 15), (-180, 20), (180, 20), (-179.5, 25)):
        out = resample_geolocated_image(image, _point(lon, 10.5))
        assert out.status.item() == RemapStatus.OK
        assert out.values.item() == pytest.approx(expected)
    assert (
        resample_geolocated_image(image, _point(0, 10.5)).status.item() == RemapStatus.OUT_OF_FIELD
    )


@pytest.mark.parametrize(
    ("lon", "lat", "target"),
    [
        ([[0, 1, 0], [0, 1, 0]], [[0, 0, 0], [1, 1, 1]], (0.5, 0.5)),  # cell overlap
        ([[0, 1], [1, 0]], [[0, 0], [1, 1]], (0.5, 0.5)),  # collapsed row inside one cell
        ([[0, 1], [1, 2]], [[0, 0], [0, 0]], (1, 0)),  # collinear cell
        ([[0, 0]], [[0, 0]], (0, 0)),  # collapsed edge
        ([[0, 0], [0, 1]], [[0, 1], [1, 2]], (0.16, 1)),  # two isolated roots in one cell
    ],
)
def test_ambiguous_native_positions_never_emit_a_stencil(lon, lat, target):
    image = _image(np.deg2rad(lon), np.deg2rad(lat))
    raster, stencils = resample_geolocated_image(image, _point(*target), with_stencils=True)
    assert raster.status.item() == RemapStatus.AMBIGUOUS
    assert np.isnan(raster.values.item()) and stencils.contributors(0, 0) == ()


def test_image_owns_input_and_validates_geometry_and_values_independently():
    values = np.array([[3]], dtype=np.float32)
    image = _image(
        np.array([[0]], dtype=np.float32), np.zeros((1, 1), dtype=np.float64), values=values
    )
    values[0, 0] = 100
    assert image.values.item() == 3 and image.values.dtype == np.float32
    assert not image.values.flags.writeable and not image.longitude_rad.flags.writeable
    cases: tuple[tuple[dict[str, Any], str], ...] = (
        ({"values": np.empty((1, 0), dtype=np.float64)}, "nonempty"),
        ({"values": np.zeros((1, 1), dtype=np.int64)}, "float32 or float64"),
        ({"valid": np.ones((1, 2), dtype=np.bool_)}, "Boolean mask"),
        ({"values": np.full((1, 1), np.nan, dtype=np.float64)}, "valid entries in values"),
        ({"altitude_m": np.full((1, 1), np.nan, dtype=np.float64)}, "valid entries in altitude"),
        ({"latitude_rad": np.full((1, 1), np.pi, dtype=np.float64)}, "valid latitudes"),
        ({"vertical_reference": " "}, "nonblank"),
    )
    for changes, error in cases:
        with pytest.raises(ValueError, match=error):
            replace(image, **changes)
    nonlocal_source = _image(np.deg2rad([[0.0, 180.0]]), np.zeros((1, 2), dtype=np.float64))
    with pytest.raises(ValueError, match="half a longitude turn"):
        resample_geolocated_image(nonlocal_source, _point(0, 0))
